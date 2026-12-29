import unittest

import numpy as np
import torch

from batchgeneratorsv2.transforms.local.brightness_gradient import BrightnessGradientAdditiveTransform
from batchgeneratorsv2.transforms.noise.rician import RicianNoiseTransform


class TestChannelStatistics(unittest.TestCase):
    """
    Transforms that keep the value range or the mean and std of the image have to do that per channel: the min, max, mean
    and std over all channels say little about a channel whose values are on another scale.
    """

    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        np.random.seed(0)
        torch.manual_seed(0)
        # one channel in [0, 1], one with CT-like values
        self.images = [torch.stack((torch.rand(shape), torch.rand(shape) * 4000 - 1000))
                       for shape in ((64, 64), (16, 32, 32))]

    def test_brightness_gradient_clips_to_the_range_of_the_channel(self):
        for image in self.images:
            for same_for_all_channels in (True, False):
                with self.subTest(ndim=image.ndim - 1, same_for_all_channels=same_for_all_channels):
                    transform = BrightnessGradientAdditiveTransform(
                        scale=(10, 30), max_strength=3., same_for_all_channels=same_for_all_channels,
                        clip_intensities=True)
                    out = transform(image=image.clone())['image']
                    for before, after in zip(image, out):
                        self.assertFalse(torch.equal(before, after))
                        self.assertGreaterEqual(after.min().item(), before.min().item())
                        self.assertLessEqual(after.max().item(), before.max().item())

    def test_rician_noise_keeps_mean_and_std_of_the_channel(self):
        for image in self.images:
            with self.subTest(ndim=image.ndim - 1):
                out = RicianNoiseTransform((0.1, 0.1))(image=image.clone())['image']
                for before, after in zip(image, out):
                    self.assertFalse(torch.equal(before, after))
                    scale = before.std().item()
                    self.assertAlmostEqual(after.mean().item(), before.mean().item(), delta=1e-3 * scale)
                    self.assertAlmostEqual(after.std().item(), before.std().item(), delta=1e-3 * scale)

    def test_rician_noise_does_not_depend_on_the_other_channels(self):
        transform = RicianNoiseTransform((0.1, 0.1))
        for image in self.images:
            with self.subTest(ndim=image.ndim - 1):
                torch.manual_seed(1)
                together = transform(image=image.clone())['image']
                other = image.clone()
                other[1] = torch.rand(image.shape[1:]) - 5
                torch.manual_seed(1)
                self.assertTrue(torch.equal(together[0], transform(image=other)['image'][0]))


if __name__ == '__main__':
    unittest.main()
