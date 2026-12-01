"""无需PS脚本签名的显式只读窗口选择；全部假窗口，不查询真实桌面。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import sample_egg_frames as sampler


class SamplerWindowEntryTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.good=dict(hwnd=42,pid=7,window_class='UnityWndClass',minimized=False)

    def test_unique_window_is_required_without_foreground_or_size_preference(self):
        self.assertEqual(sampler.unique_game_hwnd([self.good]),42)
        for windows in ([],[self.good,dict(self.good,hwnd=43)],
                        [dict(self.good,minimized=True)],[dict(self.good,window_class='other')],
                        [dict(self.good,hwnd=True)]):
            with self.subTest(windows=windows),self.assertRaises(sampler.SamplingError):
                sampler.unique_game_hwnd(windows)

    def test_explicit_auto_window_binds_once_and_keeps_capture_options(self):
        with patch.object(sampler,'game_window_candidates',return_value=[self.good]) as windows, \
                patch.object(sampler,'RealSource') as source, \
                patch.object(sampler,'sample_frames',return_value=dict(mode='real',saved_frames=24,
                    planned_frames=24,complete=True,stop_reason=None)) as capture:
            result=sampler.main(['--real','--auto-window','--backend','gdi','--minimap-mode','camera_up',
                '--map-id','felis','--sample-scenario','stationary_turn','--output',str(self.root/'new')])
        self.assertEqual(result,0)
        windows.assert_called_once_with()
        source.assert_called_once_with(42,backend='gdi')
        self.assertEqual(capture.call_args.kwargs['minimap_mode'],'camera_up')
        self.assertEqual(capture.call_args.kwargs['sample_scenario'],'stationary_turn')

    def test_mock_does_not_query_windows(self):
        with patch.object(sampler,'game_window_candidates',side_effect=AssertionError('不查询窗口')), \
                patch.object(sampler,'sample_frames',return_value=dict(mode='mock',saved_frames=1,
                    planned_frames=1,complete=True,stop_reason=None)):
            self.assertEqual(sampler.main(['--output',str(self.root/'mock')]),0)

    def test_invalid_or_unsupported_requests_reject_before_window_query(self):
        for args in (['--auto-window'],['--real','--auto-window','--hwnd','42'],
                     ['--real','--auto-window','--seconds','7']):
            with self.subTest(args=args),patch.object(sampler,'game_window_candidates') as windows:
                with self.assertRaises(SystemExit):sampler.main(args)
                windows.assert_not_called()
        with patch.object(sampler,'game_window_candidates') as windows:
            code=sampler.main(['--real','--auto-window','--minimap-mode','camera_up','--recognize','existing',
                '--data-root',str(self.root),'--map-id','felis'])
            self.assertEqual(code,2)
            windows.assert_not_called()

    def test_multiple_windows_reject_without_capturing_or_output(self):
        out=self.root/'new'
        with patch.object(sampler,'game_window_candidates',return_value=[self.good,self.good]), \
                patch.object(sampler,'RealSource') as capture:
            self.assertEqual(sampler.main(['--real','--auto-window','--output',str(out)]),2)
            capture.assert_not_called()
        self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
