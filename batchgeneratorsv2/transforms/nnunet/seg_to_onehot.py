from typing import Union, List, Tuple

import torch

from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.spatial.spatial import _label_boxes, _label_box


class MoveSegAsOneHotToDataTransform(BasicTransform):
    def __init__(self, source_channel_idx: int, all_labels: Union[Tuple[int, ...], List[int]],
                 remove_channel_from_source: bool = True):
        """
        Used in nnU-Net to append segmentations from the previous stage to the image as additional input
        Args:
            source_channel_idx:
            all_labels:
            remove_channel_from_source:
        """
        super().__init__()
        self.source_channel_idx = source_channel_idx
        self.all_labels = all_labels
        self.remove_channel_from_source = remove_channel_from_source

    def apply(self, data_dict, **params):
        seg = data_dict['segmentation'][self.source_channel_idx]
        img = data_dict['image']
        C = img.shape[0]
        # Allocate the concatenated result once and write the one-hot channels straight into their final slots,
        # instead of building a separate seg_onehot tensor and then torch.cat-copying everything again. Only the
        # one-hot tail needs zeroing; the image channels are fully overwritten anyway.
        out = torch.empty((C + len(self.all_labels), *seg.shape), dtype=img.dtype)
        out[:C] = img
        out[C:].zero_()
        # With many labels, each one is compared only inside its bounding box (one pass over seg finds them all)
        boxes = None
        if len(self.all_labels) > 4 and not (seg.dtype.is_floating_point or seg.dtype == torch.bool):
            info = torch.iinfo(seg.dtype)
            boxes = _label_boxes(seg, max([int(l) for l in self.all_labels if info.min <= l <= info.max] + [1]))
        for i, l in enumerate(self.all_labels):
            # labels that seg's dtype cannot hold are compared everywhere, as before (torch wraps them into its range)
            box = (slice(None),) if boxes is None or not info.min <= l <= info.max else _label_box(boxes, l)
            if box is not None:
                out[C + i][box][seg[box] == l] = 1
        data_dict['image'] = out
        if self.remove_channel_from_source:
            remaining_channels = [i for i in range(data_dict['segmentation'].shape[0]) if i != self.source_channel_idx]
            data_dict['segmentation'] = data_dict['segmentation'][remaining_channels]
        return data_dict
