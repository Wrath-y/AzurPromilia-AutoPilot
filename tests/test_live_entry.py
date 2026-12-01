"""实机入口默认模式只解析参数；不构造引擎或发送输入。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import app_desktop as entry


class LiveEntryTests(unittest.TestCase):
    def parse(self, name, arguments=(), frozen=True):
        with patch.object(sys, 'frozen', frozen, create=True), \
                patch.object(sys, 'executable', str(Path('C:/APAP')/name)), \
                patch.object(sys, 'argv', [name, *arguments]):
            return entry._parse_args()

    def test_named_live_executable_defaults_to_real(self):
        self.assertTrue(self.parse('APAP-实机.exe').real)

    def test_other_entrypoints_remain_simulated(self):
        for name in ('Autopilot-AzurPromilia.exe', 'Autopilot-AzurPromilia-Admin.exe', 'python.exe'):
            with self.subTest(name=name):
                self.assertFalse(self.parse(name).real)
        self.assertFalse(self.parse('APAP-实机.exe', frozen=False).real)

    def test_passive_checks_do_not_start_real_runtime(self):
        for flag in ('--preflight', '--prepare-local-resources', '--smoke-test', '--serve-only', '--dev', '--simulate'):
            with self.subTest(flag=flag):
                self.assertFalse(self.parse('APAP-实机.exe', [flag]).real)

    def test_explicit_modes_are_preserved(self):
        self.assertTrue(self.parse('Autopilot-AzurPromilia.exe', ['--real']).real)
        self.assertFalse(self.parse('APAP-实机.exe', ['--simulate']).real)

    def test_live_packaging_is_admin_and_uses_same_source(self):
        root=Path(__file__).resolve().parents[1]
        text=(root/'packaging/desktop.spec').read_text(encoding='utf-8')
        self.assertIn("name='APAP-实机', uac_admin=True", text)
        self.assertIn('COLLECT(normal, admin, live,', text)


if __name__ == '__main__':
    unittest.main()
