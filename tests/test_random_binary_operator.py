import unittest

import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import ball, disk

from batchgeneratorsv2.transforms.nnunet.random_binary_operator import (ApplyRandomBinaryOperatorTransform,
                                                                         binary_closing_torch, binary_opening_torch)

# Structuring elements that are not point-symmetric about their origin: every even-sized one, and asymmetric odd ones.
# Opening and closing must dilate and erode with the same element, which only matters for these. disk(3) and ball(3)
# are point-symmetric, for comparison.
STRUCTURE_ELEMENTS = {
    'disk(1.5), 4x4': disk(1.5, dtype=bool),
    'disk(2.5), 6x6': disk(2.5, dtype=bool),
    'disk(3), 7x7': disk(3, dtype=bool),
    '2x2 asymmetric': np.array([[1, 1], [0, 1]], dtype=bool),
    '3x3 asymmetric': np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=bool),
    '2x4 asymmetric': np.array([[1, 1, 1, 0], [0, 1, 0, 0]], dtype=bool),
    'ball(1.5), 4x4x4': ball(1.5, dtype=bool),
    'ball(2.5), 6x6x6': ball(2.5, dtype=bool),
    'ball(3), 7x7x7': ball(3, dtype=bool),
    '2x3x4 box': np.ones((2, 3, 4), dtype=bool),
    '3x3x3 asymmetric': np.pad(np.ones((2, 2, 1), dtype=bool), ((1, 0), (0, 1), (1, 1))),
}


def random_objects(rng, shape, region):
    x = np.zeros(shape, dtype=bool)
    x[region] = ndimage.binary_dilation(rng.random(x[region].shape) < (0.01 if len(shape) == 3 else 0.05),
                                        np.ones((3,) * len(shape), dtype=bool))
    return x


class TestBinaryOpeningClosing(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1234)

    def test_matches_scipy(self):
        # objects at least one structuring element away from the border, where the result does not depend on how the
        # border is handled
        for name, strel in STRUCTURE_ELEMENTS.items():
            shape = (40,) * strel.ndim
            x = random_objects(self.rng, shape, (slice(12, 28),) * strel.ndim)
            with self.subTest(strel=name):
                opened = binary_opening_torch(torch.from_numpy(x), torch.from_numpy(strel))
                closed = binary_closing_torch(torch.from_numpy(x), torch.from_numpy(strel))
                np.testing.assert_array_equal(opened.numpy(), ndimage.binary_opening(x, strel))
                np.testing.assert_array_equal(closed.numpy(), ndimage.binary_closing(x, strel))

    def test_subset_superset_idempotent(self):
        for name, strel in STRUCTURE_ELEMENTS.items():
            for touches_border in (False, True):
                shape = (40,) * strel.ndim
                region = (slice(0, 40) if touches_border else slice(12, 28),) * strel.ndim
                x = torch.from_numpy(random_objects(self.rng, shape, region))
                s = torch.from_numpy(strel)
                with self.subTest(strel=name, touches_border=touches_border):
                    opened, closed = binary_opening_torch(x, s), binary_closing_torch(x, s)
                    self.assertFalse((opened & ~x).any(), 'opening must be a subset of the input')
                    self.assertFalse((x & ~closed).any(), 'closing must be a superset of the input')
                    self.assertTrue(torch.equal(binary_opening_torch(opened, s), opened), 'opening must be idempotent')
                    self.assertTrue(torch.equal(binary_closing_torch(closed, s), closed), 'closing must be idempotent')

    def test_transform_on_one_hot_channels(self):
        # as in nnU-Net's cascade: one-hot channels of the previous stage appended to a float image
        seg = np.zeros((40, 40, 40), dtype=np.int16)
        seg[random_objects(self.rng, seg.shape, (slice(12, 28),) * 3)] = 1
        seg[12:20, 22:30, 14:24] = 2
        for operator, reference in ((binary_opening_torch, ndimage.binary_opening),
                                    (binary_closing_torch, ndimage.binary_closing)):
            with self.subTest(operator=operator.__name__):
                image = torch.cat((torch.rand(1, *seg.shape), torch.from_numpy(np.stack((seg == 1, seg == 2))).float()))
                transform = ApplyRandomBinaryOperatorTransform(channel_idx=[-1], any_of_these=(operator,),
                                                               strel_size=2.5, p_per_label=1)
                out = transform(image=image.clone())['image']
                self.assertEqual(out.dtype, torch.float32)
                expected = reference(seg == 2, ball(2.5, dtype=bool))
                np.testing.assert_array_equal(out[-1].numpy(), expected.astype(np.float32))
                torch.testing.assert_close(out[:-1], image[:-1], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
