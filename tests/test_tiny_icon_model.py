"""小模型梯度、掩膜预处理和分组质量门；合成图像不代表游戏准确率。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.perception.preprocess import prepare_patch, restore_point
from src.perception.tiny_model import ARCHITECTURE, LINEAR_ARCHITECTURE, TinyIconClassifier, train_classifier
from src.perception.evaluation import classification_metrics, dataset_readiness


class SmallModelTests(unittest.TestCase):
    def test_numerical_gradients_match_independent_finite_differences(self):
        rng = np.random.default_rng(12)
        images = rng.uniform(.1, .9, (2, 3, 32, 32)).astype(np.float32)
        model = TinyIconClassifier.initialize(3, seed=4)
        labels = np.array([0, 2])
        _, gradients = model.loss_and_gradients(images, labels, weight_decay=0)
        for key, index in (('w1', (1, 2, 1, 1)), ('b1', (1,)),
                           ('w2', (3, 1, 2, 0)), ('b2', (3,)), ('w3', (2, 11)), ('b3', (2,))):
            with self.subTest(key=key):
                before = float(model.parameters[key][index])
                model.parameters[key][index] = before+.001
                above = model.loss_and_gradients(images, labels, weight_decay=0)[0]
                model.parameters[key][index] = before-.001
                below = model.loss_and_gradients(images, labels, weight_decay=0)[0]
                model.parameters[key][index] = before
                numerical = (above-below)/.002
                self.assertAlmostEqual(float(gradients[key][index]), numerical, delta=.004)

    def test_linear_gradient_and_model_size(self):
        model = TinyIconClassifier.initialize(4, architecture=LINEAR_ARCHITECTURE)
        x = np.full((2, 3, 32, 32), .3, np.float32)
        loss, gradients = model.loss_and_gradients(x, np.array([0, 1]))
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(gradients['w3'].shape, (4, 192))
        self.assertLess(TinyIconClassifier.initialize(8).parameter_count, 250000)
        self.assertEqual(model.forward(x).shape, (2, 4))

    def test_short_training_learns_synthetic_signal_and_is_deterministic(self):
        x = np.zeros((12, 3, 32, 32), np.float32)
        labels = np.arange(12)%2
        for index, label in enumerate(labels):
            x[index, int(label), 8:24, 8:24] = 1.
        first, stats = train_classifier(x, labels, classes=2, seed=8, epochs=12, max_seconds=10)
        second, _ = train_classifier(x, labels, classes=2, seed=8, epochs=12, max_seconds=10)
        self.assertFalse(stats['production_enabled'])
        self.assertFalse(stats['budget_exhausted'])
        self.assertEqual((first.forward(x).argmax(axis=1) == labels).mean(), 1.)
        for key in first.parameters:
            np.testing.assert_array_equal(first.parameters[key], second.parameters[key])

    def test_budget_exhaustion_is_explicit_and_does_not_claim_completion(self):
        clock = iter((0., 11., 12.))
        x = np.ones((2, 3, 32, 32), np.float32)
        _, stats = train_classifier(x, np.array([0, 1]), classes=2, max_seconds=10,
                                    clock=lambda: next(clock))
        self.assertTrue(stats['budget_exhausted'])
        self.assertEqual(stats['steps'], 0)


class PreprocessTests(unittest.TestCase):
    def test_background_does_not_leak_through_resize_or_normalization(self):
        rng = np.random.default_rng(11)
        for size in (18, 40, 75):
            image = rng.integers(0, 256, (size, size+8, 3), dtype=np.uint8)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[3:-4, 5:-6] = 255
            changed = image.copy()
            changed[mask == 0] = rng.integers(0, 256, (int((mask == 0).sum()), 3), dtype=np.uint8)
            first, _, _ = prepare_patch(image, mask=mask)
            second, _, _ = prepare_patch(changed, mask=mask)
            np.testing.assert_array_equal(first, second)

    def test_model_manifest_mask_controls_runtime_preprocessing(self):
        import cv2
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from src.perception.preprocess import prepare_model_patch, ModelPreprocessor
        rng = np.random.default_rng(4)
        image = rng.integers(0, 256, (38, 38, 3), dtype=np.uint8)
        mask = np.zeros((38, 38), np.uint8)
        mask[6:33, 8:30] = 255
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'mask.png'
            ok, data = cv2.imencode('.png', mask)
            self.assertTrue(ok)
            path.write_bytes(data.tobytes())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest = SimpleNamespace(document={'provenance': {'foreground_mask': {
                'mode': 'candidate_foreground_v1', 'sha256': digest}}}, artifact=lambda role: path)
            preprocessor = ModelPreprocessor(manifest)
            first = prepare_model_patch(image, manifest)[0]
            with patch.object(Path, 'read_bytes', side_effect=AssertionError('循环内不得读盘')):
                np.testing.assert_array_equal(first, preprocessor(image)[0])
            image[mask == 0] = (255, 180, 20)
            np.testing.assert_array_equal(first, prepare_model_patch(image, manifest)[0])
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, '哈希'):
                prepare_model_patch(image, manifest)

    def test_letterbox_preserves_coordinate_mapping_and_rgb(self):
        image = np.zeros((20, 40, 3), np.uint8)
        image[:] = (10, 20, 30)
        tensor, transform, support = prepare_patch(image)
        self.assertEqual(tensor.shape, (1, 3, 32, 32))
        self.assertEqual(transform['padding'], [0, 8])
        np.testing.assert_allclose(tensor[0, :, 16, 16], np.array([30, 20, 10])/255)
        self.assertEqual(restore_point([16, 16], transform), (20., 10.))
        self.assertFalse(support[:8].any())


class EvaluationTests(unittest.TestCase):
    def test_abstention_counts_as_miss_and_empty_labels_have_no_accuracy(self):
        result = classification_metrics([
            dict(true_label='egg', predicted_label=None),
            dict(true_label='background', predicted_label='egg'),
            dict(true_label='unknown', predicted_label='egg')], ['egg', 'background'])
        self.assertEqual(result['labeled_samples'], 2)
        self.assertEqual(result['per_class']['egg']['fp'], 1)
        self.assertEqual(result['per_class']['egg']['fn'], 1)
        self.assertEqual(result['accuracy'], 0)
        self.assertIsNone(classification_metrics([], ['egg', 'background'])['accuracy'])

    def test_one_burst_cannot_be_independent_test_or_train_single_class(self):
        document = dict(classes=['egg', 'special'], samples=[dict(id=str(i), group_id='one-egg',
            split='train', synthetic=False, label=dict(class_id='egg', status='user_confirmed',
            visibility='visible')) for i in range(24)])
        result = dataset_readiness(document)
        self.assertFalse(result['ready_for_independent_evaluation'])
        self.assertEqual(result['independent_groups']['egg'], 1)
        self.assertTrue(any('special' in issue for issue in result['gaps']))


if __name__ == '__main__':
    unittest.main()
