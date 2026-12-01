"""实测准备工具：合成文件、假依赖/模型；不创建引擎、窗口或输入。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from skibo.live_setup import REQUIRED, MODEL_FILES, inspect_setup, ocr_smoke
from tools.prepare_live_test import prepare
from tools.desktop_fixture import seed_fixture,snapshot_tree


class LiveSetupContracts(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.base=Path(directory.name).resolve();self.root=self.base/'source';self.root.mkdir()
        seed_fixture(self.root,'私有测试',21)
        (self.root/'frontend/dist').mkdir(parents=True);(self.root/'frontend/dist/index.html').write_text('fixture')
        self.models=self.root/'local-models'
        for relative in MODEL_FILES:
            path=self.models/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'synthetic')
        (self.root/'assets/images').mkdir()
        (self.root/'assets/images/template.png').write_bytes(b'synthetic')
        (self.root/'assets/coco_annotations.json').write_text(json.dumps({'images':[{'id':1,'file_name':'images/template.png'}],'annotations':[{'id':1}]}))
        from PIL import Image,ImageDraw
        Image.new('RGB',(8,8),(13,74,193)).save(self.root/'assets/map/special_kibo_core8_source.png')
        mask=Image.new('L',(19,21),0);ImageDraw.Draw(mask).rectangle((5,3,13,18),fill=255)
        mask.save(self.root/'assets/map/bigmap_arrow_south_mask.png')
        for name,mode,size in (('arrow_sprite_bgr.png','RGB',(12,24)),
                               ('arrow_sprite_alpha.png','L',(12,24)),
                               ('egg_icon_rgba.png','RGBA',(10,10)),
                               ('bigmap_arrow_south.png','RGB',(14,20))):
            Image.new(mode,size).save(self.root/'assets/map'/name)
        self.distribution=lambda name:SimpleNamespace(version=REQUIRED[name] or '1')

    def inspect(self):
        return inspect_setup(self.root,self.root,model_dir=self.models,distribution=self.distribution,system='Windows',python_version=(3,12),bits=64)

    def test_preflight_is_readonly_and_never_creates_channels(self):
        before=snapshot_tree(self.root)
        report=self.inspect();self.assertTrue(report['offline_prerequisites_ok'],report)
        self.assertTrue(report['no_game_io']);self.assertEqual(snapshot_tree(self.root),before)

    def test_fresh_configuration_is_not_required_to_open_real_ui(self):
        config = self.root/'configs/SpecialKiboScanTask.json'
        config.unlink()
        before = snapshot_tree(self.root)
        report = self.inspect()
        self.assertTrue(report['offline_prerequisites_ok'], report)
        self.assertTrue(next(row for row in report['checks'] if row['key']=='task_config')['ok'])
        self.assertEqual(snapshot_tree(self.root), before)

    def test_corrupt_configuration_is_not_ignored_or_overwritten(self):
        config = self.root/'configs/SpecialKiboScanTask.json'
        config.write_bytes(b'{broken')
        self.assertFalse(self.inspect()['offline_prerequisites_ok'])
        self.assertEqual(config.read_bytes(), b'{broken')

    def test_existing_but_undecodable_map_is_not_ready(self):
        from src.map.map_data import MapRegistry
        world = MapRegistry(self.root/'assets/map').first()
        self.assertIsNotNone(world.base_image_path)
        world.base_image_path.write_bytes(b'not an image')
        report = self.inspect()
        self.assertFalse(report['offline_prerequisites_ok'])
        self.assertFalse(next(row for row in report['checks'] if row['key']=='map_image')['ok'])

    def test_missing_program_asset_blocks_preflight_before_cruise(self):
        (self.root/'assets/map/arrow_sprite_bgr.png').unlink()
        report=self.inspect()
        self.assertFalse(report['offline_prerequisites_ok'])
        failed=next(row for row in report['checks'] if row['key']=='program_assets')
        self.assertFalse(failed['ok']);self.assertIn('arrow_sprite_bgr.png',failed['detail'])

    def test_missing_models_are_not_claimed_as_ready(self):
        (self.models/'rec/rec.onnx').unlink()
        report=self.inspect();self.assertFalse(report['offline_prerequisites_ok'])
        self.assertFalse(next(row for row in report['checks'] if row['key']=='model:rec/rec.onnx')['ok'])

    def test_missing_or_escaping_template_is_a_failure(self):
        annotation=self.root/'assets/coco_annotations.json'
        for filename in ('images/missing.png','../../outside.png'):
            annotation.write_text(json.dumps({'images':[{'file_name':filename}],'annotations':[{}]}))
            self.assertFalse(self.inspect()['offline_prerequisites_ok'])

    def test_prepare_copies_whitelist_without_history_or_overwrite(self):
        before=snapshot_tree(self.root);target=self.base/'private'
        with patch('tools.prepare_live_test.inspect_setup',return_value={'offline_prerequisites_ok':True}):
            result=prepare(self.root,target,model_dir=self.models,resources=self.root)
            with self.assertRaises(ValueError):prepare(self.root,target,model_dir=self.models)
        self.assertEqual(snapshot_tree(self.root),before)
        names={item['path'] for item in result['files']}
        self.assertIn('special_kibo_outputs/patrol_routes.json',names)
        self.assertIn('configs/SpecialKiboScanTask.json',names)
        self.assertIn('local-ocr/rec/rec.onnx',names)
        self.assertFalse(any(name.startswith(('logs/','cache/','checkpoints/')) for name in names))
        script=(target/'启动真实测试.ps1').read_text(encoding='utf-8-sig')
        self.assertLess(script.index('--preflight'),script.index('--real'))
        self.assertIn('Read-Host',script);self.assertIn("-cne 'REAL'",script)

    def test_external_ocr_options_are_bound_to_exact_local_files(self):
        from src.core.ocr import OCREngine
        import sys
        module=SimpleNamespace(ONNXPaddleOcr=Mock(return_value=object()))
        with patch.dict(sys.modules,{'onnxocr':SimpleNamespace(),'onnxocr.onnx_paddleocr':module}):
            engine=OCREngine(str(self.root/'assets'),model_dir=self.models)
            self.assertTrue(engine.initialize())
        options=module.ONNXPaddleOcr.call_args.kwargs
        self.assertEqual(options['det_model_dir'],str(self.models/'det/det.onnx'))
        self.assertEqual(options['rec_char_dict_path'],str(self.models/'ppocrv5_dict.txt'))

    def test_synthetic_ocr_failure_is_not_a_game_pass(self):
        fake=Mock();fake.initialize.return_value=False;fake.status={'last_call':'unavailable'}
        result=ocr_smoke(self.root,self.models,factory=Mock(return_value=fake))
        self.assertFalse(result['ok']);self.assertEqual(result['scope'],'synthetic_blank_only')
        fake.ocr.assert_not_called()


    def test_missing_external_model_fails_before_constructing_ocr(self):
        from src.core.ocr import OCREngine
        import sys
        factory=Mock()
        module=SimpleNamespace(ONNXPaddleOcr=factory)
        with patch.dict(sys.modules,{'onnxocr':SimpleNamespace(),'onnxocr.onnx_paddleocr':module}):
            engine=OCREngine(str(self.root/'assets'),model_dir=self.root/'missing')
            self.assertFalse(engine.initialize())
        factory.assert_not_called()
        self.assertIn('缺少本地OCR文件',engine.status['initialization_error'])

    def test_frozen_spec_contains_runtime_but_no_bundled_weights(self):
        root=Path(__file__).resolve().parents[1]
        spec=(root/'packaging/desktop.spec').read_text(encoding='utf-8')
        self.assertIn("'onnxocr.onnx_paddleocr'",spec)
        self.assertIn('copy_metadata(distribution)',spec)
        self.assertIn("'/models/'",spec)
        self.assertIn("openvino_intel_cpu_plugin.dll",spec)
        self.assertIn("openvino_onnx_frontend.dll",spec)


    def test_session_log_creates_unique_files_without_overwriting_previous_evidence(self):
        import logging
        from src.core.logger import configure_session_log
        handler,first=configure_session_log(self.root)
        try:
            logging.getLogger('live-setup-test').warning('合成日志证据')
            handler.flush()
        finally:
            logging.getLogger().removeHandler(handler);handler.close()
        original=first.read_bytes()
        second_handler,second=configure_session_log(self.root)
        logging.getLogger().removeHandler(second_handler);second_handler.close()
        self.assertNotEqual(first,second)
        self.assertEqual(first.read_bytes(),original)
        self.assertIn('合成日志证据',first.read_text(encoding='utf-8'))
