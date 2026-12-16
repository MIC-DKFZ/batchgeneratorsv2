import copy
import unittest

import numpy as np
import torch
from acvl_utils.morphology.morphology_helper import label_with_component_sizes
from scipy.ndimage import gaussian_filter
from skimage.morphology import ball, disk

from batchgeneratorsv2.transforms.nnunet.random_binary_operator import ApplyRandomBinaryOperatorTransform
from batchgeneratorsv2.transforms.nnunet.remove_connected_components import \
    RemoveRandomConnectedComponentFromOneHotEncodingTransform
from batchgeneratorsv2.transforms.nnunet.seg_to_onehot import MoveSegAsOneHotToDataTransform


# The previous implementations, which work on the whole channel: the transforms must give exactly their output and
# leave the random number generators in the same state.

def binary_operator_reference(tr, img, **params):
    for a, o, s in zip(params['apply_to_channels'], params['operators'], params['strel_size']):
        workon = img[a]
        orig_dtype = workon.dtype
        workon = workon.to(bool)
        strel = disk(s, dtype=bool) if workon.ndim == 2 else ball(s, dtype=bool)
        result = o(workon, torch.from_numpy(strel))
        other_ch = [i for i in tr.channel_idx if i != a]
        if len(other_ch) > 0:
            was_added_mask = result & (~workon)
            for oc in other_ch:
                img[oc][was_added_mask] = 0
        img[a] = result.to(orig_dtype)
    return img


def remove_component_reference(tr, img, **params):
    for a in params['apply_to_channels']:
        workon = img[a].to(bool).numpy()
        if not np.any(workon):
            continue
        num_voxels = np.prod(workon.shape, dtype=np.uint64)
        lab, component_sizes = label_with_component_sizes(workon.astype(bool))
        if len(component_sizes) > 0:
            valid_component_ids = [i for i, j in component_sizes.items() if j <
                                   num_voxels * tr.dont_do_if_covers_more_than_x_percent]
            if len(valid_component_ids) > 0:
                random_component = np.random.choice(valid_component_ids)
                img[a][lab == random_component] = 0
                if np.random.uniform() < tr.fill_with_other_class_p:
                    other_ch = [i for i in tr.channel_idx if i != a]
                    if len(other_ch) > 0:
                        other_class = np.random.choice(other_ch)
                        img[other_class][lab == random_component] = 1
    return img


def onehot_reference(tr, data_dict):
    seg = data_dict['segmentation'][tr.source_channel_idx]
    img = data_dict['image']
    out = torch.zeros((img.shape[0] + len(tr.all_labels), *seg.shape), dtype=img.dtype)
    out[:img.shape[0]] = img
    for i, l in enumerate(tr.all_labels):
        out[img.shape[0] + i][seg == l] = 1
    return out


def label_map(rng, n_labels):
    """blobs of n_labels labels (some absent, some touching the border), with extra small components"""
    dim = 2 if rng.random() < 0.3 else 3
    shape = tuple(int(rng.integers(6, 48 if dim == 3 else 120)) for _ in range(dim))
    field = gaussian_filter(rng.standard_normal((n_labels + 1, *shape)), sigma=float(rng.uniform(0.7, 5)),
                            axes=tuple(range(1, dim + 1)))
    lab = field.argmax(0)
    for _ in range(int(rng.integers(0, 15))):
        c = tuple(int(rng.integers(0, s)) for s in shape)
        lab[tuple(slice(max(0, i - 1), i + 1) for i in c)] = int(rng.integers(0, n_labels + 1))
    if rng.random() < 0.3:
        lab[lab == rng.integers(1, n_labels + 1)] = 0
    return lab


def onehot_image(rng, lab, n_labels):
    onehot = np.stack([lab == i for i in range(1, n_labels + 1)]).astype(np.float32)
    return torch.from_numpy(np.concatenate([rng.standard_normal((1, *lab.shape)).astype(np.float32), onehot]))


def rng_state():
    return np.random.get_state()[1].tobytes(), torch.get_rng_state()


class TestCascadeTransforms(unittest.TestCase):
    def _run_both(self, tr, method, reference, img, params):
        state = np.random.get_state(), torch.get_rng_state()
        expected = reference(tr, img.clone(), **params)
        expected_rng = rng_state()
        np.random.set_state(state[0])
        torch.set_rng_state(state[1])
        result = method(img.clone(), **params)
        result_rng = rng_state()
        self.assertEqual(result.dtype, expected.dtype)
        self.assertTrue(torch.equal(result, expected), f'{int((result != expected).sum())} values differ')
        self.assertEqual(result_rng[0], expected_rng[0])
        self.assertTrue(torch.equal(result_rng[1], expected_rng[1]))

    def test_binary_operator(self):
        rng = np.random.default_rng(1)
        np.random.seed(1)
        torch.manual_seed(1)
        for _ in range(120):
            n_labels = int(rng.integers(1, 7))
            img = onehot_image(rng, label_map(rng, n_labels), n_labels)
            channels = list(range(-n_labels, 0))
            # fractional sizes give even-sized and off-centre balls; below 1 the ball can miss its own centre
            strel = (0.4, 1.) if rng.random() < 0.1 else (1, float(rng.choice([2, 4, 8, 10])))
            tr = ApplyRandomBinaryOperatorTransform(channel_idx=copy.copy(channels), strel_size=strel,
                                                    p_per_label=float(rng.uniform(0.3, 1)))
            params = tr.get_parameters(image=img)
            self._run_both(tr, tr._apply_to_image, binary_operator_reference, img, params)

    def test_binary_operator_unknown_operator(self):
        # an operator the transform knows nothing about is applied to the whole channel, as before
        def invert(x, strel):
            return ~x

        rng = np.random.default_rng(2)
        img = onehot_image(rng, label_map(rng, 3), 3)
        tr = ApplyRandomBinaryOperatorTransform(channel_idx=[-3, -2, -1], any_of_these=(invert,), strel_size=(1, 3))
        params = tr.get_parameters(image=img)
        self._run_both(tr, tr._apply_to_image, binary_operator_reference, img, params)

    def test_remove_connected_component(self):
        rng = np.random.default_rng(3)
        np.random.seed(3)
        torch.manual_seed(3)
        for _ in range(150):
            n_labels = int(rng.integers(1, 9))
            img = onehot_image(rng, label_map(rng, n_labels), n_labels)
            tr = RemoveRandomConnectedComponentFromOneHotEncodingTransform(
                channel_idx=list(range(-n_labels, 0)), fill_with_other_class_p=float(rng.uniform(0, 1)),
                dont_do_if_covers_more_than_x_percent=float(rng.choice([0.05, 0.25, 1.])),
                p_per_label=float(rng.uniform(0.3, 1)))
            params = tr.get_parameters(image=img)
            self._run_both(tr, tr._apply_to_image, remove_component_reference, img, params)

    def test_move_seg_as_onehot(self):
        rng = np.random.default_rng(4)
        for _ in range(150):
            n_labels = int(rng.integers(1, 12))
            lab = label_map(rng, n_labels)
            dtype = rng.choice([np.int16, np.int32, np.int64, np.uint8])
            top = 255 if dtype == np.uint8 else (30000 if dtype == np.int16 else 100000)
            values = np.sort(rng.choice(np.arange(1, top), size=n_labels, replace=False))
            seg = np.zeros(lab.shape, dtype=dtype)
            for i, v in enumerate(values):
                seg[lab == i + 1] = v
            if dtype != np.uint8 and rng.random() < 0.3:
                seg[lab == 0] = -1 if rng.random() < 0.5 else 0
            all_labels = [int(v) for v in values]
            if rng.random() < 0.3:  # a label that does not occur
                all_labels.insert(int(rng.integers(0, len(all_labels) + 1)), int(values.max()) + 3)
            img = torch.from_numpy(rng.standard_normal((2, *lab.shape)).astype(np.float32))
            segmentation = torch.from_numpy(np.stack([np.zeros_like(seg), seg]))
            tr = MoveSegAsOneHotToDataTransform(1, all_labels, remove_channel_from_source=True)
            expected = onehot_reference(tr, {'image': img, 'segmentation': segmentation})
            result = tr(image=img.clone(), segmentation=segmentation.clone())
            self.assertEqual(result['image'].dtype, expected.dtype)
            self.assertTrue(torch.equal(result['image'], expected))
            self.assertTrue(torch.equal(result['segmentation'], segmentation[:1]))


if __name__ == '__main__':
    unittest.main()
