from typing import Union, List, Tuple
import numpy as np
import torch

from batchgeneratorsv2.transforms.base.basic_transform import SegOnlyTransform


def _python_number(label):
    # numpy and torch scalars to python numbers, integral floats to int
    label = label.item() if hasattr(label, 'item') else label
    return int(label) if isinstance(label, float) and label.is_integer() else label


def _region_plan(labels: List[Tuple]) -> List[Tuple]:
    """
    (region index, index of a region it contains or None, labels left to compare), from the smallest region to the
    largest. Regions are often nested (BraTS: enhancing tumor in tumor core in whole tumor), so each region starts from
    the largest region it contains instead of comparing all of its labels again.
    """
    sets = [frozenset(i) for i in labels]
    plan, done = [], []
    for r in sorted(range(len(labels)), key=lambda r: len(sets[r])):
        base = max((d for d in done if sets[d] <= sets[r]), key=lambda d: len(sets[d]), default=None)
        remaining = [label for label in dict.fromkeys(labels[r]) if base is None or label not in sets[base]]
        plan.append((r, base, remaining))
        done.append(r)
    return plan


class ConvertSegmentationToRegionsTransform(SegOnlyTransform):
    def __init__(self, regions: Union[List[Union[int, List[int]]], Tuple[Union[int, Tuple[int, ...]]]], channel_in_seg: int = 0):
        super().__init__()
        # np.ndim instead of isinstance(i, int): torch.Tensor(np.int64(2)) is an uninitialized tensor of length 2
        self.regions = [torch.Tensor([i]) if np.ndim(i) == 0 else torch.Tensor(i) for i in regions]
        # the labels as given: float32 cannot hold every int32/int64 label
        self._plan = _region_plan([(_python_number(i),) if np.ndim(i) == 0 else tuple(_python_number(j) for j in i)
                                   for i in regions])
        self.channel_in_seg = channel_in_seg

    def _apply_to_segmentation(self, segmentation: torch.Tensor, **params) -> torch.Tensor:
        seg = segmentation[self.channel_in_seg]
        if seg.is_floating_point():
            label_range = None
        elif seg.dtype == torch.bool:
            label_range = (0, 1)
        else:
            label_range = (torch.iinfo(seg.dtype).min, torch.iinfo(seg.dtype).max)
        region_output = torch.empty((len(self.regions), *seg.shape), dtype=torch.bool, device=seg.device)
        tmp = None
        for region_id, base, labels in self._plan:
            if label_range is not None:
                # labels an integer segmentation cannot hold match no voxel: not integral, or out of the dtype's range
                # (a python int out of range would wrap around: 256 compares equal to 0 in uint8)
                labels = [i for i in labels if isinstance(i, int) and label_range[0] <= i <= label_range[1]]
            if len(labels) > 32:
                # torch.isin takes about the same time for any number of labels
                mask = torch.isin(seg, torch.tensor(labels, dtype=seg.dtype, device=seg.device))
            elif labels:
                # for a few labels, comparing with python numbers is several times faster than torch.isin. OR on uint8
                # views: on ARM CPUs, OR on bool tensors is about twice as slow as the comparison itself
                mask = seg == labels[0]
                for label in labels[1:]:
                    tmp = torch.eq(seg, label, out=tmp)
                    mask.view(torch.uint8).bitwise_or_(tmp.view(torch.uint8))
            else:
                mask = torch.zeros_like(seg, dtype=torch.bool)
            if base is not None:
                mask.view(torch.uint8).bitwise_or_(region_output[base].view(torch.uint8))
            # assigned, not written with out=: out= into a slice gives wrong results on MPS with torch 2.2
            region_output[region_id] = mask
        # we return bool here and leave it to the loss function to cast it to whatever it needs. Transferring bool to
        # device followed by cast on device should be faster than having fp32 here and transferring that
        return region_output

