import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import grid_sample

import batchgeneratorsv2.transforms.spatial.seg_corner_sampling as corner_sampling
import batchgeneratorsv2.transforms.spatial.spatial as spatial
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform


def label_map(rng, kind, shape, n_labels):
    if kind == 'noise':  # every voxel is a label boundary
        lab = rng.randint(0, n_labels, size=shape)
    elif kind == 'blocks':  # axis-aligned blocks: exact ties under exact scalings
        b = rng.randint(1, 4)
        lab = rng.randint(0, n_labels, size=tuple(-(-s // b) for s in shape))
        for ax in range(len(shape)):
            lab = np.repeat(lab, b, axis=ax)
        lab = lab[tuple(slice(0, s) for s in shape)]
    else:  # blobs
        pts = rng.rand(n_labels, len(shape)) * np.array(shape)
        grids = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
        lab = np.argmin(np.stack([sum((g - p[i]) ** 2 for i, g in enumerate(grids)) for p in pts]), 0)
    lab = lab.astype(np.int16)
    if rng.rand() < 0.5:  # nnU-Net marks the region outside the nonzero mask with -1
        lab[tuple(slice(0, rng.randint(1, max(2, s // 3))) for s in shape)] = -1
    return lab


def random_case(rng):
    dim = rng.choice([2, 3])
    shape = tuple(rng.randint(6, 24 if dim == 3 else 64, size=dim))
    patch = tuple(rng.randint(4, 22 if dim == 3 else 60, size=dim))
    kwargs = dict(seg_tiebreak=rng.choice(['nearest', 'lowest', 'highest']),
                  border_mode_seg=rng.choice(['constant', 'zeros']), padding_value_seg=-1,
                  random_crop=bool(rng.rand() < 0.5))
    r = rng.rand()
    if r < 0.3:  # exact scalings without rotation: sample points exactly on or between voxels
        s = float(rng.choice([0.5, 1.5, 2.0, 4.0]))
        kwargs.update(p_scaling=1.0, scaling=(s, s), p_synchronize_scaling_across_axes=1)
    elif r < 0.45:
        kwargs.update(p_elastic_deform=1.0, p_rotation=0.5, rotation=(-np.pi, np.pi))
    else:
        kwargs.update(p_rotation=1.0, rotation=(-np.pi, np.pi), p_scaling=0.7, scaling=(0.3, 1.5))
    channels = 2 if rng.rand() < 0.2 else 1
    seg = np.stack([label_map(rng, rng.choice(['noise', 'blocks', 'blobs']), shape, rng.choice([2, 3, 5, 9]))
                    for _ in range(channels)])
    return torch.from_numpy(seg), patch, kwargs


class TestSegCornerSampling(unittest.TestCase):
    """
    The corner path (seg_corner_sampling.py) must give exactly the labels of the per-label grid_sample path, for every
    configuration it handles, and must not depend on the last bits of torch's grid_sample.
    """

    def _compare(self, n_cases, seed):
        rng = np.random.RandomState(seed)
        for i in range(n_cases):
            seg, patch, kwargs = random_case(rng)
            out = []
            for corner_path in (False, True):
                t = SpatialTransform(patch, 0, **kwargs)
                t._seg_corner_path = corner_path
                t._corner_path_pays = lambda n_labels: n_labels > 1  # also where the dispatch would not use it
                np.random.seed(seed * 1000 + i)
                torch.manual_seed(seed * 1000 + i)
                params = t.get_parameters(image=torch.zeros((1, *seg.shape[1:])))
                if params['grid'] is None:
                    break
                out.append(t._apply_to_segmentation(seg, **params))
            if len(out) == 2:
                self.assertTrue(torch.equal(out[0], out[1]),
                                f'{int((out[0] != out[1]).sum())} voxels differ (case {i}, {kwargs})')

    def test_matches_per_label_path(self):
        self._compare(120, 0)

    def test_matches_per_label_path_with_grid_sample_only(self):
        # all boundary voxels through grid_sample (no margin decisions)
        with mock.patch.object(corner_sampling, '_MARGIN', float('inf')):
            self._compare(60, 1)

    def test_independent_of_grid_sample_rounding(self):
        # a grid_sample that differs in the last bits (float64 inside), as another compiler or CPU might: the
        # reference output changes with it, and the corner path must follow
        def grid_sample_other_rounding(input, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
            return grid_sample(input.double(), grid.double(), mode=mode, padding_mode=padding_mode,
                               align_corners=align_corners).float()
        with mock.patch.object(spatial, 'grid_sample', grid_sample_other_rounding), \
                mock.patch.object(corner_sampling, 'grid_sample', grid_sample_other_rounding):
            self._compare(60, 2)

    def test_reads_only_written_voxels(self):
        # the step-3 buffer is uninitialized; with NaN in it, any voxel read but not written would change the result
        def nan_buffer(shape, dtype):
            return torch.full(shape, float('nan'), dtype=dtype)
        with mock.patch.object(corner_sampling, '_new_buffer', nan_buffer):
            self._compare(60, 4)

    def test_many_labels_3d(self):
        rng = np.random.RandomState(3)
        seg = torch.from_numpy(label_map(rng, 'blobs', (40, 48, 44), 60)[None])
        out = []
        for corner_path in (False, True):
            t = SpatialTransform((32, 40, 36), 0, False, p_rotation=1.0, rotation=(-0.5, 0.5), p_scaling=1.0,
                                 scaling=(0.7, 1.4), border_mode_seg='constant', padding_value_seg=-1)
            t._seg_corner_path = corner_path
            np.random.seed(3)
            out.append(t._apply_to_segmentation(seg, **t.get_parameters(image=torch.zeros((1, 40, 48, 44)))))
        self.assertTrue(torch.equal(out[0], out[1]))

    def _compare_direct(self, seg, grid, tiebreak='nearest', pad=-1, border='constant'):
        out = []
        for corner_path in (False, True):
            t = SpatialTransform(tuple(grid.shape[:-1]), 0, False, seg_tiebreak=tiebreak, border_mode_seg=border,
                                 padding_value_seg=pad)
            t._seg_corner_path = corner_path
            t._corner_path_pays = lambda n_labels: n_labels > 1
            out.append(t._apply_to_segmentation(seg, grid=grid, center_location_in_pixels=None))
        self.assertTrue(torch.equal(out[0], out[1]), f'{out[0].tolist()} vs {out[1].tolist()}')

    def test_label_dtypes_and_ranges(self):
        # int8 as written by nnU-Net's preprocessing with labels up to 127 and the -1 border; label values far apart;
        # labels beyond float32's integer range with the 'nearest' tie-break; uint8 with a -1 border (not
        # representable: per-label path); int32 labels spanning the whole range
        rng = np.random.RandomState(5)
        cases = [(torch.int8, [-1, 0, 127]), (torch.int8, [-100, 0, 100]), (torch.int16, [-1, 5, 32767]),
                 (torch.int16, [-20000, 0, 20000]), (torch.int32, [0, 2 ** 31 - 1, 7]),
                 (torch.int64, [-2 ** 40, 0, 2 ** 40]), (torch.int32, [16777215, 16777219, 16777217]),
                 (torch.uint8, [0, 3, 255])]
        for dtype, values in cases:
            for tiebreak in ('nearest', 'lowest', 'highest'):
                for exact in (True, False):
                    vals = torch.tensor(values, dtype=dtype)
                    seg = vals[torch.from_numpy(rng.randint(0, len(values), size=(1, 12, 10, 9)))]
                    if exact:  # sample points on and between voxels: ties
                        g = torch.stack(torch.meshgrid(*[torch.linspace(-1.1, 1.1, 8)] * 3, indexing='ij'), -1)
                    else:
                        g = torch.rand(8, 8, 8, 3) * 2.4 - 1.2
                    self._compare_direct(seg, g, tiebreak)

    def test_label_values_beyond_float32(self):
        # labels whose float32 image is not representable in the dtype (int32 near 2^31): the nearest-neighbour label
        # goes through float32 in both paths, and converting it back is platform dependent (x86 wraps, ARM
        # saturates), so the corner path must convert exactly as the per-label path does. Lattice grids give many
        # exact ties, where the 'nearest' tie-break uses that label
        rng = np.random.RandomState(7)
        torch.manual_seed(7)
        for values in ([0, 2 ** 31 - 1, 7], [-2 ** 31, 0, 2 ** 31 - 1], [2 ** 31 - 1, 2 ** 31 - 2]):
            vals = torch.tensor(values, dtype=torch.int32)
            for border, pad in (('constant', -1), ('zeros', 0)):
                for rep in range(12):
                    seg = vals[torch.from_numpy(rng.randint(0, len(values), size=(1, 12, 10, 9)))]
                    g = torch.round((torch.rand(8, 8, 8, 3) * 2.4 - 1.2) * 8) / 8
                    self._compare_direct(seg, g, 'nearest', pad=pad, border=border)

    def test_non_finite_grid(self):
        seg = torch.from_numpy(np.random.RandomState(8).randint(0, 3, size=(1, 10, 10, 10))).to(torch.int16)
        for bad in (float('nan'), float('inf'), 1e9):
            g = torch.rand(4, 4, 4, 3) * 2 - 1
            g[1, 2, 3, 0] = bad
            self._compare_direct(seg, g)

    def test_padding_value_outside_dtype(self):
        seg = torch.from_numpy(np.random.RandomState(6).randint(0, 3, size=(1, 10, 10))).to(torch.int8)
        g = torch.rand(6, 6, 2) * 2.4 - 1.2
        self._compare_direct(seg, g, pad=300)

    def test_small_blocks(self):
        # patches of many blocks: the boundary voxels of several blocks go through step 2 together, the voxels with
        # corners on both sides of the image border in blocks of their own, and step 3 splits its points when they
        # carry many labels
        with mock.patch.object(corner_sampling, '_BLOCK', 97):
            self._compare(60, 5)
        with mock.patch.object(corner_sampling, '_BLOCK', 700), mock.patch.object(corner_sampling, '_MAX_TABLE', 600):
            self._compare(40, 6)

    def test_step_3_splits_its_points(self):
        # step 3 bounds its (labels x points) score table by halving the points. Without margin decisions every
        # boundary voxel of a noise label map goes there, a grid on the voxel centres and edges sends all of them
        rng = np.random.RandomState(13)
        torch.manual_seed(13)
        seg = torch.from_numpy(rng.randint(0, 9, size=(1, 14, 13, 12))).to(torch.int16)
        lattice = torch.stack(torch.meshgrid(*[torch.arange(-13, 14) / 12.] * 3, indexing='ij'), -1)
        with mock.patch.object(corner_sampling, '_MAX_TABLE', 600):
            self._compare_direct(seg, lattice)
            with mock.patch.object(corner_sampling, '_MARGIN', float('inf')):
                self._compare_direct(seg, torch.rand(11, 12, 13, 3) * 2.2 - 1.1, 'lowest')

    def test_independent_of_coordinate_rounding(self):
        # a grid_sample whose pixel coordinates differ slightly from the ones computed here, as another platform's
        # might: sample points on voxel centres then read their corners from the other side. The reference follows,
        # and so must the corner path, without reading a voxel it has not written
        def nan_buffer(shape, dtype):
            return torch.full(shape, float('nan'), dtype=dtype)
        for factor in (1 - 2e-6, 1 + 2e-6):
            def grid_sample_shifted(input, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
                return grid_sample(input, grid * factor, mode=mode, padding_mode=padding_mode,
                                   align_corners=align_corners)
            with mock.patch.object(spatial, 'grid_sample', grid_sample_shifted), \
                    mock.patch.object(corner_sampling, 'grid_sample', grid_sample_shifted), \
                    mock.patch.object(corner_sampling, '_new_buffer', nan_buffer):
                self._compare(60, 7)

    def test_thin_images_and_patches_beyond_the_image(self):
        # an image that is a single voxel thick has no interpolation cell inside it, one of two voxels a single
        # layer of them; a patch much larger than the image has most of its voxels beyond it
        rng = np.random.RandomState(9)
        torch.manual_seed(9)
        shapes = [((1, 12, 11), (3, 10, 9)), ((9, 1, 12), (8, 3, 10)), ((2, 7, 2), (4, 6, 4)), ((1, 1, 1), (3, 3, 3)),
                  ((5, 6, 7), (12, 14, 13)), ((1, 30), (8, 24)), ((25, 1), (20, 6)), ((2, 2), (9, 9)), ((6, 5), (30, 28))]
        for shape, patch in shapes:
            for rep in range(6):
                seg = torch.from_numpy(rng.randint(0, 3, size=(1, *shape))).to(torch.int16)
                g = torch.rand(*patch, len(shape)) * 4 - 2
                if rep % 2:  # coordinates on and between voxels, also at the border
                    g = torch.round(g * 4) / 4
                for border, pad in (('constant', -1), ('constant', 1), ('zeros', 0)):
                    self._compare_direct(seg, g, ('nearest', 'lowest', 'highest')[rep % 3], pad=pad, border=border)

    def test_coordinates_at_the_image_border(self):
        # sample points exactly on the outermost voxel centres: the patch does not reach outside
        # (_may_reach_outside is False), yet the upper corner of such a point's cell is beyond the image. Also one
        # float further out, and on every voxel centre and voxel edge of the image and of one voxel around it
        rng = np.random.RandomState(10)
        torch.manual_seed(10)
        for shape in ((8, 8, 8), (16, 16), (4, 4, 4), (6, 9, 7), (11, 5)):
            dim = len(shape)
            seg = torch.from_numpy(rng.randint(0, 3, size=(1, *shape))).to(torch.int16)
            bound = torch.tensor([1 - 1 / s for s in shape[::-1]], dtype=torch.float32)
            g = (torch.rand(*([9] * dim), dim) * 2 - 1) * bound.min()
            on_border = torch.rand(g.shape) < 0.3
            g = torch.where(on_border, torch.sign(g) * bound, g)
            if len(set(shape)) == 1:  # bound is a float32 for these sizes
                t = SpatialTransform(tuple(g.shape[:-1]), 0, False, border_mode_seg='constant', padding_value_seg=-1)
                self.assertFalse(t._may_reach_outside(g, shape))
            beyond = torch.where(on_border, torch.nextafter(g, 2 * g), g)
            half_voxels = [(torch.arange(-2, 2 * s + 3, dtype=torch.float32) + 1) / s - 1 for s in shape[::-1]]
            lattice = torch.stack(torch.meshgrid(*half_voxels[::-1], indexing='ij')[::-1], -1)
            for grid in (g, beyond, lattice):
                for tiebreak in ('nearest', 'lowest', 'highest'):
                    self._compare_direct(seg, grid, tiebreak)
                self._compare_direct(seg, grid, border='zeros', pad=0)

    def test_labels_if_at_most_two(self):
        # must agree with the label set the per-label path computes: values, order and dtype for one or two labels,
        # None for more
        def check(seg):
            expected = np.sort(pd.unique(seg.numpy().ravel()))
            got = spatial._labels_if_at_most_two(seg)
            if len(expected) > 2:
                self.assertIsNone(got, f'{expected}')
            else:
                self.assertEqual(got.dtype, seg.dtype)
                self.assertEqual(got.tolist(), expected.tolist())

        rng = np.random.RandomState(11)
        stride = spatial._LABEL_PROBE_STRIDE
        for dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            info = torch.iinfo(dtype)
            for values in ([0], [info.min], [info.max], [0, 1], [info.max - 1, info.max], [info.min, info.max],
                           [0, 2], [3, 100], [0, 1, 2], [info.min, 0, info.max], [1, 5, 9, 100]):
                for n in (1, 2, 50, stride - 1, stride, stride + 1, 3 * stride + 5):
                    seg = torch.tensor(values, dtype=dtype)[torch.from_numpy(rng.randint(0, len(values), size=n))]
                    check(seg)
                    check(seg.reshape(1, -1))
        # one voxel of another label, on and off the voxels looked at first, between and beyond the two others
        for values, other in (([0, 1], 2), ([0, 1], -1), ([0, 2], 1), ([5, 50], 20), ([5, 50], 100), ([7], 8), ([7], 90)):
            for position in (0, 1, stride, stride + 1, 2 * stride - 1, 3 * stride + 4):
                seg = torch.tensor(values, dtype=torch.int16)[torch.from_numpy(rng.randint(0, len(values), size=(5, stride)))]
                seg.view(-1)[position] = other
                check(seg)
                check(seg.t())  # not contiguous
        check(torch.zeros((0, 3), dtype=torch.int16))

    def test_label_set_of_the_whole_image(self):
        # the per-label path treats two labels differently from more, counted over the whole image: a third label
        # far from the patch, or only brought in by the padding, must count
        rng = np.random.RandomState(12)
        torch.manual_seed(12)
        for rep in range(12):
            seg = torch.from_numpy(rng.randint(0, 2, size=(1, 20, 12, 12))).to(torch.int16)
            g = torch.round((torch.rand(6, 6, 6, 3) * 0.8 - 0.4) * 32) / 32  # lattice: many exact ties
            if rep % 3 == 1:
                seg[0, -1, -1, -1] = 5  # never read
            elif rep % 3 == 2:
                g[0, 0, 0] = 1.5  # one point beyond the image: the padding label joins
            g[..., 2] = g[..., 2] * 0.5 - 0.4  # the patch stays in the first half of the first axis
            for tiebreak in ('nearest', 'lowest', 'highest'):
                self._compare_direct(seg, g, tiebreak)

    def test_label_set_passed_to_the_corner_path(self):
        # two labels (the padding label counts where the patch reaches outside) are passed on, more are not
        seg = torch.zeros((1, 10, 10, 10), dtype=torch.int16)
        seg[0, :5] = 3
        inside = torch.rand(4, 4, 4, 3) * 1.6 - 0.8
        reaching = inside.clone()
        reaching[0, 0, 0, 0] = 1.2
        three = seg.clone()
        three[0, -1, -1, -1] = 7
        for s, g, expected in ((seg, inside, [0, 3]), (seg, reaching, None), (three, inside, None),
                               (torch.full_like(seg, 3), reaching, [-1, 3])):
            t = SpatialTransform((4, 4, 4), 0, False, border_mode_seg='constant', padding_value_seg=-1)
            with mock.patch.object(spatial, 'resample_seg_channel', wraps=spatial.resample_seg_channel) as corner_path:
                t._apply_to_segmentation(s, grid=g, center_location_in_pixels=None)
            labels = corner_path.call_args[0][1]
            self.assertEqual(labels if labels is None else labels.tolist(), expected)

    def test_dispatch(self):
        self.assertTrue(SpatialTransform((8, 8, 8), 0, False)._corner_path_pays(2))
        self.assertFalse(SpatialTransform((512, 512), 0, False)._corner_path_pays(5))
        self.assertTrue(SpatialTransform((64, 64), 0, False)._corner_path_pays(40))


if __name__ == '__main__':
    unittest.main()
