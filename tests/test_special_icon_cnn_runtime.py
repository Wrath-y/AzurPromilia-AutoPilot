"""特殊奇波CNN接线与跨类别保护：合成图像、临时权重，不启动捕获或输入。"""
from pathlib import Path
import ast
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.image.actual_special_kibo import ActualSpecialKiboDetector, IconObservation
from src.image.minimap_special_icon import minimap_icon_geometry
from src.map.discovery_journal import DiscoveryJournal
from src.perception.icon_cnn4 import CLASSES_4, IconCnn4Classifier, IconPrediction
from src.perception.special_icon_cnn import (
    SpecialIconCnnDetector, ambiguous_glare_evidence, propose_special_centers,
)


def prediction(label="special_kibo", confidence=.98, margin=.96):
    return IconPrediction(label, confidence, margin,
                          {name: confidence if name == label else (1-confidence)/3 for name in CLASSES_4})


def icon(center):
    (cx, cy), _ = minimap_icon_geometry(1920, 1080)
    dx, dy = center[0]-cx, center[1]-cy
    return IconObservation(tuple(center), (round(center[0]-12), round(center[1]-12), 24, 24),
                           .98, False, (dx, dy), math.degrees(math.atan2(dx, -dy)) % 360)


class SpecialIconCnnRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        # 只用于提案测试：移动位置由几何决定，不使用任何实测图标坐标。
        self.center = (111., 151.)
        cv2.ellipse(self.frame, (111, 151), (5, 9), 0, 0, 360, (220, 80, 175), -1)

    def classifier(self, value=None):
        clf = SimpleNamespace(classes=CLASSES_4)
        clf.predict_batch = Mock(side_effect=lambda batch: [value or prediction() for _ in batch])
        return clf

    def journal(self, detector):
        clock = SimpleNamespace(now=10.)
        clock.perf_counter = lambda: clock.now
        clock.time = lambda: 1_800_000_000. + clock.now
        journal = DiscoveryJournal(detector=detector, sightings=None, egg_path=None,
            map_id='island', units_per_meter=1., radius_m=60., report={}, log=Mock(), ocr=Mock(),
            show_count=Mock(), clock=clock, boss_sites=[], snapshot_dir=Path('unused-snapshots'))
        journal._publish_live_snapshot = Mock()
        journal.record_eggs = Mock()
        return journal, clock

    def test_proposals_find_moved_purple_body_without_old_template(self):
        with patch('src.perception.special_icon_cnn.detect_special_minimap', return_value=[]):
            first = propose_special_centers(self.frame)
            moved = np.roll(self.frame, (7, 15), axis=(0, 1))
            second = propose_special_centers(moved)
        self.assertTrue(any(math.dist(row['center'], self.center) < 2 for row in first))
        self.assertTrue(any(math.dist(row['center'], (126., 158.)) < 2 for row in second))
        self.assertLessEqual(len(second), 24)

    def test_batch_rgb_geometry_and_no_per_frame_disk(self):
        classifier = self.classifier()
        detector = SpecialIconCnnDetector(classifier)
        with patch('src.perception.special_icon_cnn.detect_special_minimap', return_value=[]), \
             patch('pathlib.Path.read_bytes', side_effect=AssertionError('per-frame file read')):
            output = detector.detect(self.frame, world_visible=True)
        self.assertEqual(len(output), 1)
        batch = classifier.predict_batch.call_args.args[0]
        self.assertEqual(batch.shape[1:], (3, 32, 32))
        self.assertTrue(np.all((batch >= 0) & (batch <= 1)))
        self.assertEqual(classifier.predict_batch.call_count, 1)
        self.assertLessEqual(len(batch), 24*5)
        self.assertEqual(output[0].mode, 'clear')
        self.assertAlmostEqual(output[0].pixel_offset[0], output[0].center[0]-144.5)
        self.assertEqual(detector.rejected, [])

    def test_negative_classes_do_not_become_eggs_or_specials(self):
        for label in ('egg', 'other_icon', 'background'):
            detector = SpecialIconCnnDetector(self.classifier(prediction(label)))
            output = detector.detect(self.frame, world_visible=True)
            self.assertEqual(output, [])
            self.assertEqual(bool(detector.rejected), label != 'background')
            if detector.rejected:
                self.assertEqual(detector.rejected[0][2], 'cnn_'+label)

    def test_low_confidence_and_nonworld_do_not_create_witness(self):
        classifier = self.classifier(prediction(confidence=.89, margin=.78))
        detector = SpecialIconCnnDetector(classifier)
        self.assertEqual(detector.detect(self.frame, world_visible=False), [])
        classifier.predict_batch.assert_not_called()
        self.assertEqual(detector.detect(self.frame, world_visible=True), [])
        self.assertEqual(detector.rejected, [])
        classifier.predict_batch.reset_mock()
        self.assertEqual(detector.detect(np.zeros_like(self.frame), world_visible=True), [])
        classifier.predict_batch.assert_not_called()

    def test_glare_is_neutral_even_if_classifier_would_be_confident(self):
        frame = np.zeros_like(self.frame)
        cv2.circle(frame, (111, 151), 27, (30, 180, 245), -1)
        cv2.circle(frame, (111, 151), 8, (255, 255, 255), -1)
        classifier = self.classifier()
        detector = SpecialIconCnnDetector(classifier)
        with patch('src.perception.special_icon_cnn.propose_special_centers',
                   return_value=[dict(center=self.center, source='color_occluded')]):
            self.assertEqual(detector.detect(frame, world_visible=True), [])
        classifier.predict_batch.assert_not_called()
        self.assertEqual(detector.rejected, [])
        self.assertEqual(detector.last_diagnostics['neutral_candidates'][0]['status'], 'ambiguous_glare')
        self.assertFalse(detector.last_diagnostics['neutral_candidates'][0]['class_witness'])
        # 淡紫本体仍有颜色和形状，不因单独低饱和而被当作全白爆光。
        cv2.circle(frame, (111, 151), 8, (240, 190, 210), -1)
        self.assertIsNone(ambiguous_glare_evidence(frame, self.center))

    def test_full_white_glare_proposes_without_purple_or_old_color_candidate(self):
        frame = np.zeros_like(self.frame)
        cv2.circle(frame, (111, 151), 27, (30, 180, 245), -1)
        cv2.circle(frame, (111, 151), 8, (255, 255, 255), -1)
        classifier = self.classifier()
        detector = SpecialIconCnnDetector(classifier)
        with patch('src.perception.special_icon_cnn.detect_special_minimap', return_value=[]):
            proposals = propose_special_centers(frame)
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0]['source'], 'glare_blob')
            self.assertLess(math.dist(proposals[0]['center'], self.center), 1.)
            self.assertEqual(detector.detect(frame, world_visible=True), [])
        classifier.predict_batch.assert_not_called()
        self.assertEqual(detector.last_diagnostics['neutral_candidates'][0]['proposal_source'], 'glare_blob')
        self.assertEqual(detector.rejected, [])

    def test_hollow_gold_ring_is_neutral_without_body_pixels(self):
        frame = np.zeros_like(self.frame)
        cv2.circle(frame, (111, 151), 9, (20, 205, 255), 3)
        classifier = self.classifier()
        detector = SpecialIconCnnDetector(classifier)
        with patch('src.perception.special_icon_cnn.detect_special_minimap', return_value=[]):
            self.assertEqual(detector.detect(frame, world_visible=True), [])
        classifier.predict_batch.assert_not_called()
        self.assertEqual(detector.last_diagnostics['neutral_candidates'][0]['shape'], 'golden_ring')
        self.assertEqual(detector.last_diagnostics['neutral_candidates'][0]['proposal_source'], 'glare_blob')
        self.assertEqual(detector.rejected, [])

    def test_wrong_class_order_rejected(self):
        classifier = self.classifier()
        classifier.classes = tuple(reversed(CLASSES_4))
        with self.assertRaises(ValueError):
            SpecialIconCnnDetector(classifier)

    def test_model_missing_corrupt_and_explicit_rollback(self):
        with TemporaryDirectory() as directory, patch.dict('os.environ', {'APAP_SPECIAL_ICON_DETECTOR': ''}):
            root = Path(directory)
            template = root/'core.png'
            cv2.imwrite(str(template), np.zeros((8, 8, 3), np.uint8))
            with patch.dict('sys.modules', {'skibo.desktop': SimpleNamespace(resource_root=lambda: root/'empty-program')}):
                missing = ActualSpecialKiboDetector(template)
            self.assertFalse(missing.cnn_enabled)
            self.assertFalse(missing.cnn_selected)
            self.assertEqual(missing.status['state'], 'weights_missing')
            (root/'special_kibo_cnn.npz').write_bytes(b'not-an-npz')
            broken = ActualSpecialKiboDetector(template)
            self.assertFalse(broken.cnn_enabled)
            self.assertTrue(broken.cnn_selected)
            self.assertEqual(broken.status['state'], 'load_error')
            with patch.object(broken, '_scaled', side_effect=AssertionError('legacy fallback')):
                self.assertEqual(broken.detect(self.frame, world_visible=True), [])
            rollback = ActualSpecialKiboDetector(template, model_path=False)
            self.assertFalse(rollback.cnn_selected)
            self.assertEqual(rollback.status['state'], 'legacy_requested')

    def test_valid_model_loads_once_without_needing_legacy_template(self):
        with TemporaryDirectory() as directory, patch.dict('os.environ', {'APAP_SPECIAL_ICON_DETECTOR': ''}):
            root = Path(directory)
            path = IconCnn4Classifier.initialize().save(root/'special_kibo_cnn.npz')
            with patch.object(IconCnn4Classifier, 'load', wraps=IconCnn4Classifier.load) as load:
                detector = ActualSpecialKiboDetector(root/'absent-core.png', model_path=path)
                self.assertTrue(detector.cnn_enabled)
                self.assertTrue(detector.cnn_selected)
                self.assertEqual(len(detector.status['model_sha256']), 64)
                detector.detect(np.zeros_like(self.frame), world_visible=True)
                detector.detect(np.zeros_like(self.frame), world_visible=True)
                self.assertEqual(load.call_count, 1)

    def test_setup_smoke_nullable_template_result_without_live_import(self):
        # 只编译返回字典表达式，不导入 live_setup、不构造任务或加载底图。
        path = Path(__file__).resolve().parents[1]/'skibo/live_setup.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'task_setup_smoke')
        statement = next(node for node in function.body if isinstance(node, ast.Return))
        expression = compile(ast.Expression(statement.value), str(path), 'eval')
        common = dict(maps=[{'name': 'fixture'}], channels=False, task=SimpleNamespace(icon=None, name='fixture'), arrow=[])
        for template in (None, np.zeros((8, 8, 3), np.uint8)):
            result = eval(expression, {}, dict(common, icon=SimpleNamespace(template=template, status={'state': 'ready'})))
            self.assertEqual(result['special_icon_shape'], None if template is None else [8, 8, 3])
            self.assertEqual(result['special_icon_detector'], {'state': 'ready'})
            self.assertTrue(result['ok'])

    def test_program_weight_fallback_but_explicit_missing_path_stays_legacy(self):
        with TemporaryDirectory() as directory, patch.dict('os.environ', {'APAP_SPECIAL_ICON_DETECTOR': ''}):
            root = Path(directory)
            template = root/'data/core.png'
            template.parent.mkdir()
            cv2.imwrite(str(template), np.zeros((8, 8, 3), np.uint8))
            model = IconCnn4Classifier.initialize().save(root/'program/assets/map/special_kibo_cnn.npz')
            with patch.dict('sys.modules', {'skibo.desktop': SimpleNamespace(resource_root=lambda: root/'program')}):
                default = ActualSpecialKiboDetector(template)
                self.assertTrue(default.cnn_enabled)
                self.assertEqual(Path(default.status['model_path']), model)
                explicit = ActualSpecialKiboDetector(template, model_path=root/'explicit-missing.npz')
                self.assertFalse(explicit.cnn_selected)
                self.assertEqual(explicit.status['state'], 'weights_missing')

    def _confirmed_tracker(self, with_egg=False):
        from src.perception.icon_multitrack import MultiIconTracker
        tracker = MultiIconTracker()
        for index, stamp in enumerate((10., 10.2)):
            tracker.update(self.frame, frame_id=str(index), captured_at=stamp, context=('offline', 0),
                specials=[icon(self.center)], eggs=[((170., 150.), 50., 30.)] if with_egg else [])
        return tracker

    def test_neutral_current_measurement_keeps_old_class_witness_and_identity(self):
        from src.map.special_kibo_sightings import _shared_egg_identity
        tracker = self._confirmed_tracker(with_egg=True)
        neutral = [dict(status='ambiguous_glare', center=[113., 153.], class_witness=False,
                        frame_id='glow', captured_at=10.4)]
        with patch.object(tracker, '_flow', return_value=None), patch.object(tracker, '_patch_flow', return_value=(None, {})):
            result = tracker.update(self.frame, frame_id='glow', captured_at=10.4, context=('offline', 0),
                specials=[], eggs=[((170., 150.), 50., 30.)], neutral=neutral)
        self.assertEqual(len(result.specials), 1)
        self.assertEqual(len(result.eggs), 1)
        evidence = result.specials[0].tracking_evidence
        self.assertEqual(evidence['track_id'], 1)
        self.assertEqual(evidence['center'], [113., 153.])
        self.assertEqual(evidence['witness_captured_at'], 10.2)
        self.assertEqual(evidence['support']['kind'], 'neutral_glare')
        self.assertTrue(evidence['image_supported'])
        self.assertFalse(evidence['support']['class_witness_renewed'])
        self.assertIsNotNone(_shared_egg_identity(result.specials[0], (113.,153.), 10.4, label='special'))
        from copy import deepcopy
        for field, value in (('class_witness_renewed', True), ('frame_id', 'wrong'), ('context', ['other', 1])):
            bad = deepcopy(evidence)
            bad['support'][field] = value
            self.assertIsNone(_shared_egg_identity(SimpleNamespace(tracking_evidence=bad), (113.,153.), 10.4, label='special'))

    def test_neutral_cannot_create_or_confirm_new_class_and_never_renews_three_second_expiry(self):
        from src.perception.icon_multitrack import MultiIconTracker
        tracker = MultiIconTracker()
        def glow(stamp, identity, center=self.center):
            return [dict(status='ambiguous_glare', center=center, class_witness=False,
                         frame_id=identity, captured_at=stamp)]
        pending = tracker.update(self.frame, frame_id='new', captured_at=1., context=('offline', 0),
            specials=[], eggs=[], neutral=glow(1., 'new'))
        self.assertFalse(pending.specials or pending.eggs or tracker._tracks)
        tracker = self._confirmed_tracker()
        with patch.object(tracker, '_flow', return_value=None), patch.object(tracker, '_patch_flow', return_value=(None, {})):
            for index in range(1, 17):
                stamp = 10.2+index*.19
                identity = 'g'+str(index)
                result = tracker.update(self.frame, frame_id=identity, captured_at=stamp, context=('offline', 0),
                    specials=[], eggs=[], neutral=glow(stamp, identity))
                if stamp <= 13.2:
                    self.assertEqual(len(result.specials), 1)
                    self.assertEqual(result.evidence['special'][0]['witness_captured_at'], 10.2)
                    self.assertLessEqual(len(result.evidence['special'][0]['source_history']), 16)
                else:
                    self.assertFalse(result.specials)
                    self.assertFalse(tracker._tracks)

    def test_neutral_rejects_wrong_source_gap_duplicate_and_ambiguous_links(self):
        def run(neutral, stamp=10.4, identity='g'):
            tracker = self._confirmed_tracker()
            with patch.object(tracker, '_flow', return_value=None), patch.object(tracker, '_patch_flow', return_value=(None, {})):
                return tracker.update(self.frame, frame_id=identity, captured_at=stamp, context=('offline', 0),
                    specials=[], eggs=[], neutral=neutral)
        row = dict(status='ambiguous_glare', center=self.center, class_witness=False, frame_id='g', captured_at=10.4)
        self.assertFalse(run([dict(row, frame_id='old')]).specials)
        self.assertFalse(run([dict(row, captured_at=11.3)], stamp=11.3).specials)
        self.assertFalse(run([row, dict(row, center=(113.,151.))]).specials)
        self.assertFalse(run([row], identity='1', stamp=10.2).specials)
        self.assertFalse(run([dict(row, center=(120.,151.))]).specials)

    def test_neutral_does_not_flip_to_opposite_class_or_clear_an_offset_negative(self):
        tracker = self._confirmed_tracker()
        row = dict(status='ambiguous_glare', center=self.center, class_witness=False, frame_id='g', captured_at=10.4)
        with patch.object(tracker, '_flow', return_value=None), patch.object(tracker, '_patch_flow', return_value=(None, {})):
            result = tracker.update(self.frame, frame_id='g', captured_at=10.4, context=('offline', 0),
                specials=[], eggs=[((116.,151.),50.,30.)], neutral=[row])
        self.assertFalse(result.specials or result.eggs)
        detector = SimpleNamespace(cnn_enabled=True, cnn_diagnostics={'neutral_candidates': [row]})
        journal, _ = self.journal(detector)
        self.assertFalse(journal._cnn_track_veto('special', self.center, [((114.,153.),'cnn','cnn_egg')]))
        # 偏移10像素的相反模型类别仍属于同一重叠裁片，双模型冲突显式弃权。
        detector.cnn_diagnostics = {}
        rejected = []
        specials, eggs, model = journal._arbitrate_special_cnn([icon(self.center)], [],
            [((121.,151.),50.,30.)], rejected, scale=1.)
        self.assertFalse(specials or eggs or model)
        self.assertEqual(rejected[0][2], 'cnn_model_class_conflict')

    def test_cnn_journal_has_no_color_union_or_color_veto(self):
        observation = icon(self.center)
        detector = SimpleNamespace(cnn_enabled=True, cnn_selected=True, cnn_status={'state': 'ready'},
            cnn_diagnostics={}, cnn_rejected=[], detect=Mock(return_value=[observation]))
        journal, _ = self.journal(detector)
        journal._track = Mock(return_value=([observation], []))
        with patch('src.image.minimap_special_icon.detect_special_minimap', side_effect=AssertionError('legacy union')), \
             patch('src.image.minimap_special_icon.can_exclude_special_minimap', side_effect=AssertionError('legacy veto')), \
             patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[]):
            journal.capture(self.frame, force=True)
        self.assertEqual(journal._track.call_args.args[0], [observation])
        self.assertEqual(journal.report['special_icon_detector']['state'], 'ready')

    def test_source_aware_same_center_arbitration_keeps_separate_egg(self):
        detector = SimpleNamespace(cnn_enabled=True)
        journal, _ = self.journal(detector)
        special = icon(self.center)
        same = (self.center, 50., 30.)
        separate = ((170., 150.), 50., 30.)
        rejected = []
        specials, eggs, model_eggs = journal._arbitrate_special_cnn([special], [same, separate], (), rejected, scale=1.)
        self.assertEqual(specials, [special])
        self.assertEqual(eggs, [separate])
        self.assertEqual(model_eggs, [])
        self.assertEqual(rejected, [])
        specials, eggs, model_eggs = journal._arbitrate_special_cnn([special], [same, separate], [same], rejected, scale=1.)
        self.assertEqual(specials, [])
        self.assertEqual(eggs, [separate])
        self.assertEqual(model_eggs, [])
        self.assertEqual(rejected[-1][2], 'cnn_model_class_conflict')
        self.assertEqual(len(journal.report['special_icon_detector']['class_arbitration']['model_conflicts']), 1)

    def test_neutral_glare_defers_only_same_center_legacy_egg(self):
        detector = SimpleNamespace(cnn_enabled=True, cnn_diagnostics={
            'neutral_candidates': [dict(center=self.center, status='ambiguous_glare')]})
        journal, _ = self.journal(detector)
        same = (self.center, 50., 30.)
        separate = ((170., 150.), 50., 30.)
        rejected = []
        specials, eggs, model = journal._arbitrate_special_cnn([], [same, separate], (), rejected, scale=1.)
        self.assertEqual(specials, [])
        self.assertEqual(eggs, [separate])
        self.assertEqual(model, [])
        self.assertEqual(rejected[0][2], 'ambiguous_glare')
        self.assertFalse(journal._cnn_track_veto('special', self.center, rejected))
        _, eggs, model = journal._arbitrate_special_cnn([], [same, separate], [same], [], scale=1.)
        self.assertEqual(eggs, [separate])
        self.assertEqual(model, [])
        self.assertEqual(journal.report['special_icon_detector']['class_arbitration']['model_egg_glare_deferred'], [list(self.center)])

    def test_distinct_special_and_egg_survive_shared_tracking(self):
        detector = SimpleNamespace(cnn_enabled=True)
        journal, clock = self.journal(detector)
        journal.configure_shared_icon_tracking(True, variant='multitracked')
        journal._shared_runtime.context = ('offline', 'route', 0)
        special = icon(self.center)
        egg = ((170., 150.), 50., 30.)
        for index in range(2):
            clock.now = 10.+index*.2
            specials, eggs, _ = journal._shared_track([special], [egg], [], self.frame,
                frame_id=str(index), captured_at=clock.now, pose=None, pose_error=0., verified=False, stamp=clock.now)
        self.assertEqual(len(specials), 1)
        self.assertEqual(len(eggs), 1)
        self.assertEqual(tuple(eggs[0][0]), egg[0])
        # 明确其他类别本帧撤销旧特殊轨迹；独立蛋轨迹及原源时间保留。
        clock.now += .2
        specials, eggs, _ = journal._shared_track([], [egg], [(self.center, 'cnn', 'cnn_other_icon')], self.frame,
            frame_id='2', captured_at=clock.now, pose=None, pose_error=0., verified=False, stamp=clock.now)
        self.assertEqual(specials, [])
        self.assertEqual(len(eggs), 1)
        self.assertTrue(all(track.label == 'egg' for track in journal._shared_runtime.tracker._tracks))

    def test_background_and_uncertainty_do_not_veto_strong_track(self):
        journal, _ = self.journal(SimpleNamespace(cnn_enabled=True))
        self.assertFalse(journal._cnn_track_veto('special', self.center, [(self.center, 'cnn', 'cnn_background')]))
        self.assertFalse(journal._cnn_track_veto('special', self.center, []))
        self.assertTrue(journal._cnn_track_veto('special', self.center, [(self.center, 'cnn', 'known_boss')]))
        self.assertFalse(journal._cnn_track_veto('egg', self.center, [(self.center, 'cnn', 'cnn_egg')]))


if __name__ == '__main__':
    unittest.main()
