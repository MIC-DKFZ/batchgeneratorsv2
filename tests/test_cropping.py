import unittest

import torch

from batchgeneratorsv2.transforms.utils.cropping import crop_tensor


class TestCropping(unittest.TestCase):
    def test_constant_crop_outside_input(self):
        for shape, center, size in [
            ((2, 5, 5), (-3, 2), (3, 3)),
            ((2, 5, 5), (7, 2), (3, 3)),
            ((1, 4, 5, 6), (2, -7, 12), (2, 4, 3)),
        ]:
            with self.subTest(shape=shape, center=center):
                image = torch.ones(shape, dtype=torch.int16)
                crop = crop_tensor(image, center, size, pad_kwargs={'value': -7})
                expected = image.new_full((shape[0], *size), -7)
                torch.testing.assert_close(crop, expected)

    def test_partial_overlap_at_both_edges(self):
        image = torch.arange(25).reshape(1, 5, 5)
        crop = crop_tensor(image, (0, 4), (4, 3), pad_kwargs={'value': -1})
        expected = image.new_full((1, 4, 3), -1)
        expected[:, 2:, :2] = image[:, :2, 3:]
        torch.testing.assert_close(crop, expected)
