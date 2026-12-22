import unittest

import numpy as np
import torch

from batchgeneratorsv2.transforms.intensity.brightness import BrightnessAdditiveTransform


class TestBrightnessAdditiveTransform(unittest.TestCase):
    """
    The shift comes from a Gaussian (mu, sigma), whether or not the channels share it. With synchronize_channels=True it
    used to be drawn uniformly between mu and sigma, so mu=0 never made an image darker and mu > sigma raised.
    """

    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        np.random.seed(0)
        torch.manual_seed(0)

    @staticmethod
    def _sample_shifts(n=4000, **kwargs):
        transform = BrightnessAdditiveTransform(**kwargs)
        return torch.stack([transform(image=torch.zeros((2, 1, 1)))['image'].flatten() for _ in range(n)])

    def test_shift_is_gaussian(self):
        for synchronize_channels in (True, False):
            for mu, sigma in ((0, 0.5), (1, 0.5), (-0.3, 0.2)):
                with self.subTest(synchronize_channels=synchronize_channels, mu=mu, sigma=sigma):
                    shifts = self._sample_shifts(mu=mu, sigma=sigma, synchronize_channels=synchronize_channels)[:, 0]
                    self.assertAlmostEqual(shifts.mean().item(), mu, delta=0.1 * sigma)
                    self.assertAlmostEqual(shifts.std().item(), sigma, delta=0.1 * sigma)
                    # 68 % of a Gaussian, but 58 % of a uniform distribution, are within one std of the mean
                    self.assertAlmostEqual(((shifts - mu).abs() < sigma).float().mean().item(), 0.683, delta=0.04)

    def test_synchronize_channels_shares_the_shift(self):
        shifts = self._sample_shifts(n=20, mu=0, sigma=0.5, synchronize_channels=True)
        self.assertTrue(torch.equal(shifts[:, 0], shifts[:, 1]))
        shifts = self._sample_shifts(n=20, mu=0, sigma=0.5, synchronize_channels=False)
        self.assertFalse((shifts[:, 0] == shifts[:, 1]).any())


if __name__ == '__main__':
    unittest.main()
