from typing import Optional, Tuple

import torch


def bounding_box(mask: torch.Tensor) -> Optional[Tuple[slice, ...]]:
    """
    Bounding box of the True voxels of a bool tensor as a tuple of slices, None if there are none. Tensors that are
    not on the CPU get the whole tensor as their box.

    One pass over the mask plus one over the box: the last axis is found inside the box of the others. In numpy,
    because torch's bool reductions along an axis are several times slower.
    """
    if mask.device.type != 'cpu' or mask.ndim == 0:
        return tuple(slice(0, s) for s in mask.shape)
    m = mask.numpy()
    if m.ndim == 1:
        nz = m.nonzero()[0]
        return (slice(int(nz[0]), int(nz[-1]) + 1),) if nz.size else None
    head = m.any(-1)  # every axis but the last
    box = []
    for ax in range(head.ndim):
        other = tuple(i for i in range(head.ndim) if i != ax)
        nz = (head.any(other) if other else head).nonzero()[0]
        if nz.size == 0:
            return None
        box.append(slice(int(nz[0]), int(nz[-1]) + 1))
    nz = m[tuple(box)].reshape(-1, m.shape[-1]).any(0).nonzero()[0]
    return tuple(box) + (slice(int(nz[0]), int(nz[-1]) + 1),)
