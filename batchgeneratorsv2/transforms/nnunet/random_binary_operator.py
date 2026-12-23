from time import time
from typing import Union, List, Tuple, Callable

import numpy as np
import torch
from skimage.morphology import ball, disk

from batchgeneratorsv2.helpers.bounding_box import bounding_box
from batchgeneratorsv2.helpers.fft_conv import fft_conv
from batchgeneratorsv2.helpers.scalar_type import RandomScalar, sample_scalar
from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform


def binary_dilation_torch(input_tensor, structure_element):
    # Convert the boolean tensor to float
    input_tensor = input_tensor.float()

    # Get the number of dimensions of the input tensor
    num_dims = input_tensor.dim()

    # Prepare the structure element for convolution
    # Adding extra dimensions to match the input shape for convolution
    if num_dims == 2:  # For 2D inputs
        structure_element = structure_element.unsqueeze(0).unsqueeze(0).float()
    elif num_dims == 3:  # For 3D inputs, adding batch dimension
        structure_element = structure_element.unsqueeze(0).unsqueeze(0).float()
    else:
        raise ValueError("Input tensor must be 2D (X, Y) or 3D (X, Y, Z).")

    # Perform the convolution
    # if num_dims == 2:  # 2D convolution
    #     output = F.conv2d(input_tensor.unsqueeze(0).unsqueeze(0), structure_element, padding='same')
    # elif num_dims == 3:  # 3D convolution
    #     output = F.conv3d(input_tensor.unsqueeze(0).unsqueeze(0), structure_element, padding='same')
    output = torch.round(fft_conv(input_tensor.unsqueeze(0).unsqueeze(0), structure_element, padding='same'), decimals=0)

    # Threshold to get binary output
    output = output > 0

    # Squeeze the batch dimension out and convert to bool
    return output.squeeze(0).squeeze(0).bool()


def binary_erosion_torch(input_tensor, structure_element):
    return ~binary_dilation_torch(~input_tensor, structure_element)


def _binary_dilation_unreflected(input_tensor, structure_element):
    # binary_dilation_torch dilates with the point reflection of structure_element, binary_erosion_torch erodes with
    # structure_element itself. Opening and closing need the same element for both. Flipping the input and the result
    # does that. Flipping structure_element is not enough: for even sizes the reflection also moves the origin.
    dims = tuple(range(input_tensor.ndim))
    return torch.flip(binary_dilation_torch(torch.flip(input_tensor, dims), structure_element), dims)


def binary_opening_torch(input_tensor, structure_element):
    return _binary_dilation_unreflected(binary_erosion_torch(input_tensor, structure_element), structure_element)


def binary_closing_torch(input_tensor, structure_element):
    return binary_erosion_torch(_binary_dilation_unreflected(input_tensor, structure_element), structure_element)


# How many dilations / erosions each of the operators above is made of
_N_STEPS = {binary_dilation_torch: 1, binary_erosion_torch: 1, binary_opening_torch: 2, binary_closing_torch: 2}


def _window(workon: torch.Tensor, operator: Callable, strel: np.ndarray):
    """
    The part of the channel the operator's result can differ from 0 in: the label's bounding box, grown along each
    axis by the structuring element's reach (half its size) per dilation / erosion step. Inside it, computing on the
    window alone gives the same result as computing on the whole channel: a dilation reads at most that far, and
    erosion = ~dilation(~x) of a structuring element that contains its origin is False outside the label anyway, so
    the window's zero padding never shows. Outside it, every operator here returns False.
    Returns None for a channel without the label, the whole channel where that does not apply (an operator we know
    nothing about, a structuring element without its origin).
    """
    whole = tuple(slice(0, s) for s in workon.shape)
    n_steps = _N_STEPS.get(operator)
    if n_steps is None or not strel[tuple((s - 1) // 2 for s in strel.shape)]:
        return whole
    box = bounding_box(workon)
    if box is None:
        return None
    return tuple(slice(max(0, b.start - n_steps * (k // 2)), min(s, b.stop + n_steps * (k // 2)))
                 for b, k, s in zip(box, strel.shape, workon.shape))


def _zero_at(img: torch.Tensor, channels: List[int], box: Tuple[slice, ...], mask: torch.Tensor):
    """img[c][box][mask] = 0 for every c in channels"""
    if not (img.is_contiguous() and img.device.type == 'cpu'):
        for c in channels:
            img[c][box][mask] = 0
        return
    # one index_put_ over all channels at the flat positions of the masked voxels
    idx = torch.nonzero(mask)
    flat = torch.zeros(idx.shape[0], dtype=torch.long)
    stride = 1
    for d in range(mask.ndim - 1, -1, -1):
        flat += (idx[:, d] + box[d].start) * stride
        stride *= img.shape[d + 1]
    ch = torch.tensor([c % img.shape[0] for c in channels], dtype=torch.long)
    img.view(img.shape[0], -1).index_put_((ch[:, None], flat[None]), torch.zeros((), dtype=img.dtype))


class ApplyRandomBinaryOperatorTransform(ImageOnlyTransform):
    def __init__(self,
                 channel_idx: Union[int, List[int], Tuple[int, ...]],
                 any_of_these: Tuple[Callable, ...] = (binary_dilation_torch, binary_erosion_torch, binary_closing_torch, binary_opening_torch),
                 strel_size: RandomScalar = (1, 10),
                 p_per_label: float = 1):
        """
        We use fft conv. Slower for small kernels but boi does it perform on larger kernels

        Args:
            channel_idx:
            any_of_these:
            strel_size:
            p_per_label:
        """
        super().__init__()
        if not isinstance(channel_idx, (list, tuple)):
            channel_idx = [channel_idx]
        if isinstance(channel_idx, tuple):
            channel_idx = list(channel_idx)
        self.channel_idx = channel_idx
        self.any_of_these = any_of_these
        self.strel_size = strel_size
        self.p_per_label = p_per_label

    def get_parameters(self, **data_dict) -> dict:
        # this needs to be applied in random order to the channels
        np.random.shuffle(self.channel_idx)
        apply_to_channels = [self.channel_idx[i] for i, j in enumerate(torch.rand(len(self.channel_idx)) < self.p_per_label) if j]
        operators = [np.random.choice(self.any_of_these) for _ in apply_to_channels]
        strel_size = [sample_scalar(self.strel_size, image=data_dict['image'], channel=a) for a in apply_to_channels]
        return {
            'apply_to_channels': apply_to_channels,
            'operators': operators,
            'strel_size': strel_size,
        }

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        for a, o, s in zip(params['apply_to_channels'], params['operators'], params['strel_size']):
            # this is a binary map so bool is fine
            workon = img[a]#.numpy()
            orig_dtype = workon.dtype
            workon = workon.to(bool)
            if workon.ndim == 2:
                strel = disk(s, dtype=bool)
            else:
                strel = ball(s, dtype=bool)
            # Only the window around the label is computed (the FFTs of the whole patch per label made this the most
            # expensive transform of the cascade by far with many labels). Same result: the window gets the same
            # integer counts out of fft_conv, whose rounding error (~1e-3) is far from the 0.5 that round() tolerates
            box = _window(workon, o, strel)
            if box is None:  # empty channel: every operator returns an empty map and adds nothing elsewhere
                img[a].zero_()
                continue
            w = workon[box]
            result = o(w, torch.from_numpy(strel))
            other_ch = [i for i in self.channel_idx if i != a]
            if len(other_ch) > 0:
                was_added_mask = result & (~w)
                if was_added_mask.any():
                    _zero_at(img, other_ch, box, was_added_mask)
            img[a].zero_()
            img[a][box] = result.to(orig_dtype)
        return img


# class ApplyRandomBinaryOperatorTransformNpy(ImageOnlyTransform):
#     def __init__(self,
#                  channel_idx: Union[int, List[int], Tuple[int, ...]],
#                  any_of_these: Tuple[Callable, ...] = (binary_dilation, binary_erosion, binary_closing, binary_opening),
#                  strel_size: ScalarType = (1, 10),
#                  p_per_label: float = 1):
#         """
#         We stick to the nnunet implementation and dont optimize. This is a TODO for the future
#
#         Args:
#             channel_idx:
#             any_of_these:
#             strel_size:
#             p_per_label:
#         """
#         super().__init__()
#         if not isinstance(channel_idx, (list, tuple)):
#             channel_idx = [channel_idx]
#         if isinstance(channel_idx, tuple):
#             channel_idx = list(channel_idx)
#         self.channel_idx = channel_idx
#         self.any_of_these = any_of_these
#         self.strel_size = strel_size
#         self.p_per_label = p_per_label
#
#     def get_parameters(self, **data_dict) -> dict:
#         # this needs to be applied in random order to the channels
#         np.random.shuffle(self.channel_idx)
#         apply_to_channels = [self.channel_idx[i] for i, j in enumerate(torch.rand(len(self.channel_idx)) < self.p_per_label) if j]
#         operators = [np.random.choice(self.any_of_these) for _ in apply_to_channels]
#         strel_size = [sample_scalar(self.strel_size, image=data_dict['image'], channel=a) for a in apply_to_channels]
#         return {
#             'apply_to_channels': apply_to_channels,
#             'operators': operators,
#             'strel_size': strel_size,
#         }
#
#     def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
#         for a, o, s in zip(params['apply_to_channels'], params['operators'], params['strel_size']):
#             # this is a binary map so bool is fine
#             workon = img[a].numpy()
#             orig_dtype = workon.dtype
#             workon = workon.astype(bool)
#             if workon.ndim == 2:
#                 strel = disk(s, dtype=bool)
#             else:
#                 strel = ball(s, dtype=bool)
#             result = o(workon, strel)
#             other_ch = [i for i in self.channel_idx if i != a]
#             if len(other_ch) > 0:
#                 was_added_mask = result & (~workon)
#                 for oc in other_ch:
#                     img[oc][was_added_mask] = 0
#             img[a] = torch.from_numpy(result)
#         return img


if __name__ == '__main__':
    torch.set_num_threads(1)

    tr = ApplyRandomBinaryOperatorTransform(
        channel_idx=(0, 1),
        strel_size=1,
    )

    times_torch = []
    for _ in range(10):
        # img = (torch.rand((1, 128, 128, 128)) < 0.5).to(torch.int16)
        # img = torch.cat((img, 1 - img))
        img = torch.zeros((1, 50, 50, 50))
        img[0, :10, :10, :10] = 1
        data_dict = {'image': torch.cat((img, 1 - img))}
        st = time()
        out = tr(**data_dict)
        times_torch.append(time() - st)
    print('torch', np.mean(times_torch))

    # from batchviewer import view_batch
    # view_batch(torch.cat((img, 1 - img)), out['image'], torch.cat((img, 1 - img)) - out['image'])