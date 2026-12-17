import unittest

import numpy as np
import torch

from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform


class TestConvertSegmentationToRegions(unittest.TestCase):
    """Each region must contain exactly the voxels whose label is one of the region's labels, whatever the dtype."""

    def _check(self, seg, regions, expected_labels):
        out = ConvertSegmentationToRegionsTransform(regions, channel_in_seg=1)(segmentation=seg)['segmentation']
        self.assertEqual(out.dtype, torch.bool)
        self.assertEqual(out.shape, (len(regions), *seg.shape[1:]))
        for region_id, labels in enumerate(expected_labels):
            expected = np.isin(seg[1].numpy(), labels)
            self.assertTrue(np.array_equal(out[region_id].numpy(), expected), (seg.dtype, regions[region_id]))

    def test_dtypes(self):
        rng = np.random.RandomState(1234)
        regions = [1, (1, 2, 3), (3,), [2, 5], 4]
        for dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.float32):
            with self.subTest(dtype=dtype):
                seg = torch.from_numpy(rng.randint(0, 6, (2, 7, 9, 11))).to(dtype)
                self._check(seg, regions, [[1], [1, 2, 3], [3], [2, 5], [4]])

    def test_labels_no_voxel_can_have(self):
        # out of range of the dtype (a python int would wrap around: 256 compares equal to 0 in uint8) or not integral
        seg = torch.tensor([[[0, 1, 255]], [[0, 1, 255]]], dtype=torch.uint8)
        self._check(seg, [256, -1, (1, 511), (0.5, 255)], [[], [], [1], [255]])
        seg = torch.tensor([[[0, 1, -1]], [[0, 1, -1]]], dtype=torch.int16)
        self._check(seg, [2 ** 16, -2 ** 16, (1.5,)], [[], [], []])

    def test_large_labels(self):
        # float32 cannot hold 2 ** 24 + 1, the labels must be compared as given
        seg = torch.tensor([[[0, 2 ** 24, 2 ** 24 + 1]], [[0, 2 ** 24, 2 ** 24 + 1]]], dtype=torch.int32)
        self._check(seg, [2 ** 24 + 1, (2 ** 24,), [0, 2 ** 24 + 1]], [[2 ** 24 + 1], [2 ** 24], [0, 2 ** 24 + 1]])
        seg = seg.to(torch.int64) + 2 ** 40
        self._check(seg, [2 ** 40 + 1, np.int64(2 ** 40 + 2 ** 24 + 1)], [[2 ** 40 + 1], [2 ** 40 + 2 ** 24 + 1]])

    def test_nested_and_overlapping_regions(self):
        # regions start from the largest region they contain: any order, duplicates, partial overlaps, empty regions
        seg = torch.from_numpy(np.random.RandomState(4321).randint(0, 6, (1, 8, 9, 10))).to(torch.int8)
        for regions in ([(1, 2, 3), (2, 3), (3,)], [(3,), (1, 2, 3), (2, 3)], [(2, 3), (3,), (1, 2, 3), 3, (3, 2)],
                        [(1, 2), (2, 3), (3, 1), (1, 2, 3, 4)], [(1, 1, 2), (), (2,), (5, 2, 1)], [()], []):
            with self.subTest(regions=regions):
                out = ConvertSegmentationToRegionsTransform(regions)(segmentation=seg)['segmentation']
                self.assertEqual(out.shape, (len(regions), *seg.shape[1:]))
                for region_id, labels in enumerate(regions):
                    expected = np.isin(seg[0].numpy(), labels)
                    self.assertTrue(np.array_equal(out[region_id].numpy(), expected), regions[region_id])

    def test_many_labels(self):
        # above 32 labels left to compare, torch.isin is used: same masks, also with labels no voxel can have
        rng = np.random.RandomState(99)
        regions = [tuple(range(1, 41)), tuple(range(1, 41)) + (0.5, 300, -200), tuple(range(1, 101)), (5,),
                   tuple(range(5, 60))]
        for dtype in (torch.int8, torch.int16, torch.float32):
            with self.subTest(dtype=dtype):
                seg = torch.from_numpy(rng.randint(0, 110, (2, 6, 7, 8))).to(dtype)
                self._check(seg, regions, [list(r) for r in regions])
        seg = torch.from_numpy(rng.randint(0, 2, (2, 6, 7, 8))).to(torch.bool)
        self._check(seg, [tuple(range(2, 40)), tuple(range(1, 40)), (0, 2), 2], [[], [1], [0], []])

    def test_numpy_integer_regions(self):
        # torch.Tensor(np.int64(2)) is an uninitialized tensor of length 2, not the label 2
        seg = torch.tensor([[[0, 1, 2, 7]], [[0, 1, 2, 7]]], dtype=torch.int16)
        self._check(seg, [np.int64(2), np.int64(7), (np.int64(1), 2), np.array([1, 7])], [[2], [7], [1, 2], [1, 7]])


if __name__ == '__main__':
    unittest.main()
