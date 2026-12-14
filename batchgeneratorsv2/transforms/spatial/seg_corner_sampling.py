"""
Segmentation resampling for SpatialTransform at a cost that hardly depends on the number of labels, with exactly the
output of the per-label grid_sample path in SpatialTransform._apply_to_segmentation.

That path runs one grid_sample per label over the whole source and keeps the argmax. But at an output voxel only the
labels found at the 2^dim source voxels that bilinear interpolation reads (its corners) can score above zero, so:

  1. Corners carrying a single label: that label wins (it scores ~SCALE, every other label 0). This is decided from
     the corner indices alone. Voxels with a coordinate within _EPS of an integer, where a last-bit difference in
     torch's coordinate computation could move a corner, are not decided here but in step 3.
     Nearly every voxel has its corners inside the image, at constant offsets from the lowest one, or all of them
     outside, where they are padding (_settle_uniform_cells); only the voxels with corners on both sides of the
     image border need their corner indices clamped and the corners outside replaced by the padding label.
  2. The other voxels (label boundaries, a few % of a 3D patch): if, by the corner weights, the best label beats every
     other one, or the two-label threshold, by at least _MARGIN, it is the result. The margin (2 out of SCALE = 1000)
     exceeds the float16 rounding of the scores (<= 0.25 each) plus any difference between implementations of the
     coordinate and weight computation, which is ~1e-7 relative to the source extent per axis (see MAX_EXTENT), so
     no correct implementation of grid_sample can decide differently.
  3. The rest (near-ties, and the voxels set aside in step 1) is scored by torch's own grid_sample, run only at those
     voxels: the source voxels they read are zeroed in a scratch buffer, then for every label occurring at their
     corners the label's indicator is written there, grid_sample is evaluated at just these points, and the voxels
     are zeroed again. The nearest neighbour for the 'nearest' tie-break comes from grid_sample(mode='nearest') the
     same way. The decision rule is the reference's, applied to these scores.

Nothing here reproduces torch's interpolation arithmetic: decisions that could depend on it are left to grid_sample.
This relies on grid_sample computing each output point independently of the others (true of its CPU kernels), since
step 3 evaluates it on a subset of the points. Setting _MARGIN to infinity sends every boundary voxel through step 3
(slower, same output).

Covers mode_seg='bilinear' with 'zeros' / 'constant' padding, align_corners=False, integer label maps whose padding
label fits their dtype, and sources up to MAX_EXTENT per axis (corner_sampling_supported); anything else stays on the
reference path.
"""
from typing import List, Tuple

import numpy as np
import torch
from torch.nn.functional import grid_sample

SCALE = 1000.  # SpatialTransform's scale_factor for the label indicators
_EPS = 1e-3    # voxels
_MARGIN = 2.0  # in units of SCALE
_BLOCK = 1 << 15  # voxels per block: the temporaries of a block stay in cache
_MAX_TABLE = 1 << 22  # step 3 keeps a (labels x points) float16 score table; its blocks are split to stay below this
# allocation of the step-3 buffer. Uninitialized on purpose: only the voxels grid_sample reads are ever set (zeroed
# first, then each label's indicator, then zeroed again), so zero-filling the whole source per call (memory traffic
# that hurts with many concurrent workers) is not needed. The tests replace it with a NaN-filled buffer
_new_buffer = torch.empty


# Largest source extent (voxels per axis) the tolerances above are argued for: the coordinate computation's rounding
# grows with the extent (~1e-7 relative), and at 4096 it stays below _EPS and, summed over three axes plus float16
# rounding, below _MARGIN. nnU-Net's enlarged patches are a few hundred voxels.
MAX_EXTENT = 4096


def corner_sampling_supported(spatial_shape, dtype: torch.dtype, pad_label: float, grid: torch.Tensor,
                              grid_range=None) -> bool:
    """
    Integer label maps whose padding label is representable in their dtype (the per-label path wraps it otherwise),
    sources within MAX_EXTENT, and finite grids of sane magnitude (corner indices are converted to integers here;
    converting NaN or huge values is platform dependent, so such grids stay on the per-label path).
    grid_range: torch.aminmax(grid), if the caller has it.
    """
    if dtype.is_floating_point or dtype == torch.bool or not float(pad_label).is_integer():
        return False
    info = torch.iinfo(dtype)
    if not (info.min <= pad_label <= info.max and max(spatial_shape) <= MAX_EXTENT):
        return False
    gmin, gmax = torch.aminmax(grid) if grid_range is None else grid_range
    return bool(torch.isfinite(gmin) and torch.isfinite(gmax)) and max(-float(gmin), float(gmax)) <= 64


class CornerGeometry:
    """Source shape and sampling grid of one _apply_to_segmentation call, shared by all channels."""

    def __init__(self, spatial_shape: Tuple[int, ...], grid: torch.Tensor):
        self.shape = tuple(spatial_shape)
        self.dim = len(self.shape)
        self.grid = grid.reshape(-1, self.dim)
        self.n = self.grid.shape[0]
        self.size = [self.shape[self.dim - 1 - k] for k in range(self.dim)]  # grid axis k is spatial axis dim-1-k
        self.strides = [int(np.prod(self.shape[self.dim - k:])) for k in range(self.dim)]
        self.itype = torch.int32 if int(np.prod(self.shape)) < 2 ** 31 else torch.int64
        # flat-index offsets of the 2^dim corners of an interpolation cell from its lowest corner; bit k of the corner
        # number: upper voxel along grid axis k (the order of voxels())
        self.offsets = np.array([sum(self.strides[k] for k in range(self.dim) if (j >> k) & 1)
                                 for j in range(1 << self.dim)], dtype=np.int32 if self.itype == torch.int32 else np.int64)
        self._buffer = None

    def buffer(self) -> torch.Tensor:
        """the step-3 buffer, shared by all channels of the call"""
        if self._buffer is None:
            self._buffer = _new_buffer((1, 1) + self.shape, dtype=torch.float32)
        return self._buffer

    def coords(self, g) -> list:
        """
        pixel coordinates along each grid axis (align_corners=False), up to rounding. g: (m, dim) grid points, as a
        tensor or as a numpy array (same float32 values either way)
        """
        xs = []
        for k in range(self.dim):
            x = g[:, k] + 1  # ((g + 1) * size - 1) / 2 with one temporary
            x *= self.size[k]
            x -= 1
            x /= 2
            xs.append(x)
        return xs

    def voxels(self, candidates: List[List[torch.Tensor]]):
        """
        All combinations of the per-axis candidate indices: flat source indices (clamped into the image) and whether
        each voxel is inside the image.
        """
        lins, inside = [None], [None]
        for k in range(self.dim):
            new_lins, new_inside = [], []
            for i in candidates[k]:
                ok = (i >= 0) & (i <= self.size[k] - 1)
                t = i.clamp(0, self.size[k] - 1) * self.strides[k]
                for lin, ins in zip(lins, inside):
                    new_lins.append(t if lin is None else lin + t)
                    new_inside.append(ok if ins is None else ins & ok)
            lins, inside = new_lins, new_inside
        return lins, inside


def _gather(flat: torch.Tensor, lins, inside, pad_label: int) -> torch.Tensor:
    """labels at the given voxels, pad_label outside the image; (K, m)"""
    pad = torch.tensor(pad_label, dtype=flat.dtype)
    return torch.stack([torch.where(ins, flat.index_select(0, lin), pad) for lin, ins in zip(lins, inside)])


def resample_seg_channel(seg: torch.Tensor, labels: torch.Tensor, pad_label: int, may_reach_outside: bool,
                         tiebreak: str, geo: CornerGeometry, out_shape) -> torch.Tensor:
    """
    One channel of SpatialTransform._apply_to_segmentation for mode_seg='bilinear' with zeros/constant padding.
    labels: the channel's label set as the reference computes it (with pad_label added if may_reach_outside). None
    stands for any set of more than two labels: the reference only treats two labels differently (one score against
    half of SCALE instead of an argmax), and the corners know the labels that matter at each voxel.
    """
    flat = seg.reshape(-1)
    result = torch.empty(geo.n, dtype=seg.dtype)
    two_labels = labels is not None and len(labels) == 2
    exact, exact_near, outside = [], [], []
    waiting = []  # boundary voxels and the labels at their corners (2^dim, m), collected for step 2

    def decide_boundary(at_least: int):
        if sum(w[0].numel() for w in waiting) < at_least:
            return
        sel, corner_labels = (torch.cat(w, -1) for w in zip(*waiting))
        waiting.clear()
        for i in range(0, sel.numel(), _BLOCK):
            idx = sel[i:i + _BLOCK]
            decided, winner = _decide_by_margin(geo.coords(geo.grid.index_select(0, idx)),
                                                corner_labels[:, i:i + _BLOCK], labels, two_labels, seg.dtype)
            result[idx] = winner
            exact.append(idx[~decided])

    # step 1 for the voxels whose corners are all inside the image, or all outside: nearly all of them
    for s in range(0, geo.n, _BLOCK):
        boundary, corner_labels, beyond, near = _settle_uniform_cells(flat, geo, s, min(geo.n, s + _BLOCK), pad_label,
                                                                      result)
        outside.append(beyond)
        exact_near.append(near)
        waiting.append((boundary, corner_labels))
        decide_boundary(_BLOCK)
    # step 1 for the others: corner indices clamped into the image, padding label at the corners outside
    outside = torch.cat(outside)
    for s in range(0, outside.numel(), _BLOCK):
        sel = outside[s:s + _BLOCK]
        x0 = [torch.floor(x).to(geo.itype) for x in geo.coords(geo.grid.index_select(0, sel))]
        corner_labels = _gather(flat, *geo.voxels([[c, c + 1] for c in x0]), pad_label)
        result[sel] = corner_labels[0]
        boundary = torch.nonzero((corner_labels != corner_labels[:1]).any(0)).squeeze(1)
        waiting.append((sel[boundary], corner_labels[:, boundary]))
        decide_boundary(_BLOCK)
    decide_boundary(1)
    for idx, widen in ((torch.cat(exact) if exact else None, False), (torch.cat(exact_near), True)):
        if idx is None or idx.numel() == 0:
            continue
        buf = geo.buffer()
        for s in range(0, idx.numel(), _BLOCK):
            sel = idx[s:s + _BLOCK]
            result[sel] = _resample_exact(flat, buf, geo, geo.grid.index_select(0, sel), labels, pad_label,
                                          may_reach_outside, tiebreak, seg.dtype, widen)
    return result.reshape(out_shape)


def _settle_uniform_cells(flat: torch.Tensor, geo: CornerGeometry, s: int, e: int, pad_label: int,
                          result: torch.Tensor):
    """
    Step 1 for the voxels s..e of the patch whose corners all lie inside the image, or all outside. Inside, they are
    constant offsets from the lowest corner and none of them is padding, so their labels are read without the
    clamping and masking of voxels() and _gather(). Writes the label of the voxels whose corners carry one label to
    result. Returns the voxels whose corners carry several labels together with those labels (2^dim, m), the voxels
    with corners on both sides of the image border, and the voxels set aside for step 3 (a coordinate within _EPS of
    an integer; not among the others).

    In numpy, on views of the same memory: its comparisons and reductions of small integer and bool arrays are
    several times faster than torch's, and the values are the same.
    """
    # a cell lies inside the image if its lowest corner is within [0, size - 2] on every axis; an image that is a
    # single voxel thick has no such cell
    has_cells = min(geo.shape) > 1
    near = np.zeros(e - s, dtype=bool)
    known = np.full(e - s, has_cells)  # the corner labels below are the voxel's
    x0, lin = [], 0
    for k, x in enumerate(geo.coords(geo.grid.detach().numpy()[s:e])):
        t = np.rint(x)
        t -= x
        near |= np.abs(t, out=t) < _EPS
        x0.append(np.floor(x, out=x))
        lowest = np.clip(x0[k], 0, max(geo.size[k] - 2, 0), out=t)
        known &= lowest == x0[k]
        lin = lin + lowest.astype(geo.offsets.dtype) * geo.strides[k]
    # lin is a cell inside the image for every voxel, if not the voxel's own (see known); without such cells, a voxel
    # of the image. torch's index_select is faster than numpy's take
    idx = torch.from_numpy(lin[None] + (geo.offsets if has_cells else 0 * geo.offsets)[:, None])
    corner_labels = flat.index_select(0, idx.view(-1)).view(idx.shape).numpy()
    if not known.all():
        # both candidates outside the image along some axis: every corner is padding
        far = np.zeros(e - s, dtype=bool)
        for k in range(geo.dim):
            far |= (x0[k] < -1) | (x0[k] > geo.size[k] - 1)
        corner_labels[:, far] = pad_label
        known |= far
    result.numpy()[s:e] = corner_labels[0]
    known &= ~near
    boundary = np.flatnonzero((corner_labels[1:] != corner_labels[0]).any(0) & known)
    return (torch.from_numpy(boundary + s), torch.from_numpy(corner_labels[:, boundary]),
            torch.from_numpy(np.flatnonzero(~(known | near)) + s), torch.from_numpy(np.flatnonzero(near) + s))


def _decide_by_margin(xs, L, labels, two_labels: bool, dtype):
    """
    Boundary voxels (coordinates xs, corner labels L) whose outcome no rounding difference can change. Scores from
    the corner weights (any summation order: only the margin matters); the padding label's score (padding formula)
    equals the weight of its corners up to float rounding.
    """
    w_lo, w_hi = [], []
    for x in xs:
        f = torch.floor(x)
        w_hi.append(x - f)
        w_lo.append((f + 1) - x)
    dim = len(xs)
    weights = []
    for corner in range(1 << dim):
        w = None
        for k in range(dim):
            wk = w_hi[k] if (corner >> k) & 1 else w_lo[k]
            w = wk if w is None else w * wk
        weights.append(w)
    W = torch.stack(weights) * SCALE
    if two_labels:
        lo, hi = int(labels[0]), int(labels[1])
        score_hi = (W * (L == hi)).sum(0)
        decided = (score_hi - SCALE / 2).abs() >= _MARGIN
        winner = torch.where(score_hi > SCALE / 2, torch.tensor(hi, dtype=dtype), torch.tensor(lo, dtype=dtype))
        return decided, winner
    # Most boundary voxels lie between two labels, the smallest and the largest at their corners: the two scores
    # directly (numpy: faster on small integer arrays)
    Wn, Ln = W.numpy(), L.numpy()
    lo, hi = Ln.min(0), Ln.max(0)
    is_lo, is_hi = Ln == lo, Ln == hi
    score_lo, score_hi = (Wn * is_lo).sum(0), (Wn * is_hi).sum(0)
    decided = torch.from_numpy(np.abs(score_hi - score_lo) >= _MARGIN)
    winner = torch.from_numpy(np.where(score_hi > score_lo, hi, lo))
    more = torch.from_numpy(np.flatnonzero(~(is_lo | is_hi).all(0)))
    if more.numel():
        # three or more labels at the corners. Summed weight of each distinct corner label: sort the corners by
        # label, sum over runs of equal labels
        Ls, order = torch.sort(L[:, more], dim=0)
        C = torch.cumsum(W[:, more].gather(0, order), 0)
        starts = torch.ones_like(Ls, dtype=torch.bool)
        starts[1:] = Ls[1:] != Ls[:-1]
        ends = torch.ones_like(Ls, dtype=torch.bool)
        ends[:-1] = starts[1:]
        rows = torch.arange(Ls.shape[0]).unsqueeze(1).expand_as(Ls)
        first = torch.where(starts, rows, 0).cummax(0).values
        before = torch.cat((torch.zeros_like(C[:1]), C[:-1]), 0).gather(0, first)
        runs = torch.where(ends, C - before, float('-inf'))
        top, arg = runs.max(0)
        second = runs.scatter(0, arg[None], float('-inf')).max(0).values
        decided[more] = (top - second) >= _MARGIN
        winner[more] = Ls.gather(0, arg[None])[0]
    return decided, winner.to(dtype)


def _resample_exact(flat, buf, geo: CornerGeometry, gpts, labels, pad_label: int, may_reach_outside: bool,
                    tiebreak: str, dtype, widen: bool) -> torch.Tensor:
    """
    The reference's result at the points gpts (m, dim), with all interpolation done by grid_sample. widen: these
    points have a coordinate within _EPS of an integer, where torch's floor may land on either side, so they get
    3 candidate voxels on such axes instead of 2.
    """
    dim, m = geo.dim, gpts.shape[0]
    xs = geo.coords(gpts)
    x0 = [torch.floor(x).to(geo.itype) for x in xs]
    if widen:
        r = [torch.round(x).to(geo.itype) for x in xs]
        nk = [(x - torch.round(x)).abs() < _EPS for x in xs]
        cands = [[torch.where(nk[k], r[k] - 1, x0[k]), torch.where(nk[k], r[k], x0[k] + 1),
                  torch.where(nk[k], r[k] + 1, x0[k] + 1)] for k in range(dim)]
    else:
        cands = [[x0[k], x0[k] + 1] for k in range(dim)]
    lins, inside = geo.voxels(cands)
    slots = _gather(flat, lins, inside, pad_label)  # (K, m)
    if widen:
        # every candidate voxel carries one label: whichever corners torch picks, the point is uniform
        uniform = (slots == slots[:1]).all(0)
        if bool(uniform.any()):
            out = slots[0].to(dtype)
            rest = torch.nonzero(~uniform).squeeze(1)
            if rest.numel():
                out[rest] = _resample_exact(flat, buf, geo, gpts.index_select(0, rest), labels, pad_label,
                                            may_reach_outside, tiebreak, dtype, True)
            return out
    lins_t, inside_t = torch.stack(lins), torch.stack(inside)
    # distinct (label, point) pairs grouped by label, so that each label only touches its own points
    srt = torch.sort(slots, dim=0).values
    first = torch.ones_like(srt, dtype=torch.bool)
    first[1:] = srt[1:] != srt[:-1]
    pair_label = srt[first]
    pair_point = torch.arange(m).expand(srt.shape[0], m)[first]
    order = torch.argsort(pair_label, stable=True)
    pair_label, pair_point = pair_label[order], pair_point[order]
    L, counts = torch.unique_consecutive(pair_label, return_counts=True)
    if len(L) * m > _MAX_TABLE and m > 256:
        # many labels at these points: in two halves, so that the score table below stays within _MAX_TABLE
        return torch.cat([_resample_exact(flat, buf, geo, g, labels, pad_label, may_reach_outside, tiebreak, dtype,
                                          widen) for g in (gpts[:m // 2], gpts[m // 2:])])
    # in-image candidate voxels grouped by their label. They are zeroed first, so scoring label u only needs SCALE at
    # u's voxels (also at voxels none of u's points reads: that is u's true indicator value anyway)
    vox_label = slots[inside_t]
    vox_lin = lins_t[inside_t]
    order = torch.argsort(vox_label, stable=True)
    vox_label, vox_lin = vox_label[order], vox_lin[order]
    vl, vc = torch.unique_consecutive(vox_label, return_counts=True)
    where = dict(zip(vl.tolist(), zip((torch.cumsum(vc, 0) - vc).tolist(), vc.tolist())))
    bflat = buf.view(-1)
    bflat[vox_lin] = 0  # every voxel these points can read (the nearest-neighbour voxels are among them)
    scores = torch.zeros((len(L), m), dtype=torch.float16)  # row: rank of the label in L
    o = 0
    for row, (u, c) in enumerate(zip(L.tolist(), counts.tolist())):
        pts = pair_point[o:o + c]
        o += c
        pad_formula = may_reach_outside and u == pad_label
        if pad_formula:
            # the reference samples (indicator - 1) * SCALE and adds SCALE: -SCALE at every in-image non-pad voxel
            idx = vox_lin[vox_label != u]
            value = -SCALE
        elif u in where:
            st, cnt = where[u]
            idx = vox_lin[st:st + cnt]
            value = SCALE
        else:
            # u only occurs at candidate voxels outside the image that torch does not read (widened candidates of a
            # patch that does not reach outside): its score is 0
            continue
        bflat[idx] = value
        g = gpts.index_select(0, pts).reshape((1, pts.numel()) + (1,) * (dim - 1) + (dim,))
        out = grid_sample(buf, g, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(-1)
        bflat[idx] = 0
        if pad_formula:
            out = out + SCALE
        scores[row, pts] = out.to(torch.float16)
    # nearest neighbour as the reference computes it: grid_sample(mode='nearest') of (seg - pad_label), + pad_label
    shift = float(pad_label)
    rn = [torch.round(x).to(geo.itype) for x in xs]
    half = [(x - f - 0.5).abs() < _EPS for x, f in zip(xs, x0)]  # rounding could go either way
    nlins, ninside = geo.voxels([[torch.where(half[k], x0[k], rn[k]), torch.where(half[k], x0[k] + 1, rn[k])]
                                 for k in range(dim)])
    nidx = torch.cat([lin[ins] for lin, ins in zip(nlins, ninside)])
    bflat[nidx] = flat.index_select(0, nidx).to(torch.float32) - shift
    nn = grid_sample(buf, gpts.reshape((1, m) + (1,) * (dim - 1) + (dim,)), mode='nearest', padding_mode='zeros',
                     align_corners=False).reshape(-1)
    bflat[nidx] = 0
    # converted to the label dtype exactly as the reference does (float -> dtype, whatever that conversion does on
    # this platform for values the float cannot represent), then compared with the labels
    nn_label = (nn + shift).to(dtype).to(torch.int64)
    return _decide(slots, scores, L, nn_label, labels, tiebreak, dtype)


def _decide(slots, scores, L, nn_label, labels, tiebreak: str, dtype) -> torch.Tensor:
    """
    SpatialTransform's decision rule, from the float16 scores of the labels found at each point's voxels. Rows of
    `scores` are the ranks of the labels in L (sorted), looked up with searchsorted in int64, so label values of any
    range and dtype are fine.
    """
    m = slots.shape[1]
    L64 = L.to(torch.int64)
    half = torch.tensor(SCALE / 2, dtype=torch.float16)
    if labels is not None and len(labels) == 2:
        lo, hi = int(labels[0]), int(labels[1])
        row = int(torch.searchsorted(L64, torch.tensor([hi])).clamp_max(len(L) - 1))
        # where hi is not among the candidate labels it scores 0 (as in the reference, up to the padding formula's
        # float rounding, which cannot reach half)
        score_hi = scores[row] if int(L64[row]) == hi else torch.zeros(m, dtype=torch.float16)
        better = (score_hi >= half) if tiebreak == 'highest' else (score_hi > half)
        res = torch.where(better, torch.tensor(hi, dtype=dtype), torch.tensor(lo, dtype=dtype))
        if tiebreak == 'nearest':
            # the reference writes its nearest-neighbour sample here whether or not it is one of the labels
            res = torch.where(score_hi == half, nn_label.to(dtype), res)
        return res
    slot_scores = scores.gather(0, torch.searchsorted(L64, slots.to(torch.int64)))
    best = slot_scores.max(0).values
    is_best = slot_scores == best
    info = torch.iinfo(slots.dtype)
    if tiebreak == 'highest':
        res = torch.where(is_best, slots, torch.tensor(info.min, dtype=slots.dtype)).max(0).values
    else:
        res = torch.where(is_best, slots, torch.tensor(info.max, dtype=slots.dtype)).min(0).values
    if tiebreak == 'nearest':
        # the reference uses the nearest-neighbour sample only where it equals one of the labels and has the top
        # score; it is one of each point's candidate voxels, so if it is a label, that label was scored there
        row = torch.searchsorted(L64, nn_label).clamp_max(len(L) - 1)
        found = L64[row] == nn_label
        nn_score = scores.gather(0, row[None])[0]
        res = torch.where(found & (nn_score == best), nn_label.to(res.dtype), res)
    return res.to(dtype)
