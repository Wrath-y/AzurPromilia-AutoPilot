"""语言入口合同；语言包与 OCR 结果均在测试中独立构造。"""
import json
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.data.lang import (
    DEFAULT_LOCALE, LangAccessor, LangModule, LangNode, LocaleCode,
    build_matcher, get_lang_accessor, get_lang_module_value,
    get_supported_locales, normalize_locale,
)


class LangContracts(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.lang = LangAccessor("en-US")
        self.lang._lang_root = self.root

    def write_module(self, data, name="patrol"):
        (self.root / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def test_public_locale_inputs_and_executor_name(self):
        class OtherLocale(Enum):
            JA = "ja-JP"
        for value, expected in (("ZH-cn", "zh_CN"), ("EN_us", "en_US"),
                                (LocaleCode.ko_KR, "ko_KR"), (OtherLocale.JA, "ja_JP"),
                                (None, DEFAULT_LOCALE), ("not-a-locale", DEFAULT_LOCALE)):
            self.assertEqual(normalize_locale(value), expected)
            self.assertEqual(get_lang_accessor(value).locale, expected)
        task = SimpleNamespace(executor=SimpleNamespace(locale=SimpleNamespace(name=lambda: "zh-TW")))
        self.assertEqual(get_lang_accessor(task).locale, "zh_TW")
        self.assertEqual(get_lang_accessor(SimpleNamespace(locale="es-ES")).locale, "es_ES")
        self.assertEqual(set(get_supported_locales()), {member.value for member in LocaleCode})

    def test_broken_locale_provider_falls_back(self):
        def failed():
            raise RuntimeError("测试语言提供者故障")
        task = SimpleNamespace(locale=SimpleNamespace(name=failed))
        self.assertEqual(get_lang_accessor(task).locale, DEFAULT_LOCALE)

    def test_attribute_string_and_matcher_pattern_priorities_stay_distinct(self):
        data = {"string": "文本", "pattern": "^正则$", "terms": ["词表"]}
        module = LangModule({"button": data})
        self.assertEqual(module.button, "文本")
        for matched in (module.get("button"), build_matcher(data), build_matcher(LangNode(data)),
                        get_lang_module_value(SimpleNamespace(patrol=module), "patrol", "button")):
            self.assertEqual(matched.pattern, "^正则$")
        self.assertEqual(LangModule({"button": {"terms": ["甲", "乙"]}}).button, ["甲", "乙"])
        self.assertEqual(build_matcher({"terms": ["甲", "乙"]}), ["甲", "乙"])

    def test_empty_fields_keep_existing_entry_point_semantics(self):
        module = LangModule({"button": {"string": "", "pattern": "button"}})
        self.assertEqual(module.button, "")
        self.assertEqual(module.get("button").pattern, "button")
        self.assertEqual(LangModule({"button": {"terms": []}}).button, [])
        self.assertIsNone(build_matcher({"terms": []}))

    def test_nested_attribute_and_dictionary_access(self):
        module = LangModule({"panel": {"nested": {"title": {"string": "标点"}}}})
        self.assertEqual(module.panel.nested.title, "标点")
        self.assertEqual(module["panel"]["nested"]["title"], "标点")
        self.assertIsNone(module.panel.missing)
        with self.assertRaises(KeyError):
            module["missing"]
        node = LangNode({"string": "文本", "pattern": "表达式", "terms": ["词"]})
        self.assertEqual((node.string, node.pattern, node.terms), ("文本", "表达式", ["词"]))

    def test_empty_node_representation_and_matcher_do_not_recurse(self):
        node = LangNode({})
        self.assertIs(build_matcher(node), node)
        self.assertEqual(str(node), "<LangNode {}>")
        self.assertEqual(repr(node), str(node))
        self.assertIsNone(build_matcher({}))
        self.assertIsNone(build_matcher(17))
        self.assertEqual(build_matcher("传送"), "传送")
        self.assertEqual(str(LangNode({"pattern": "传.?送"})), "传.?送")

    def test_invalid_regex_fails_without_silently_switching_fields(self):
        for pattern in ("[", 17, ["错误"]):
            data = {"pattern": pattern, "string": "回退文本"}
            self.assertIsNone(build_matcher(data))
            module = LangModule({"button": {"pattern": pattern}})
            self.assertIsNone(module.button)
            self.assertIsNone(module.get("button"))
            self.assertEqual(get_lang_module_value(SimpleNamespace(patrol=module), "patrol", "button", "缺失"), "缺失")

    def test_locale_selection_and_first_non_null_fallback(self):
        self.write_module({
            "selected": {"en_US": {"string": "Teleport"}, "zh_CN": {"string": "传送"}},
            "defaulted": {"ja_JP": {"string": "転送"}, "zh_CN": {"string": "传送"}},
            "any": {"en_US": None, "ja_JP": {"string": "転送"}},
            "alias": {"EN-us": {"string": "Alias"}},
            "ignored": ["错误形状"],
        })
        self.assertEqual(self.lang.patrol.selected, "Teleport")
        self.assertEqual(self.lang.patrol.defaulted, "传送")
        self.assertEqual(self.lang.patrol.any, "転送")
        self.assertEqual(self.lang.patrol.alias, "Alias")
        self.assertIsNone(self.lang.patrol.ignored)
        self.lang.locale = "zh-TW"
        self.assertEqual(self.lang.patrol.defaulted, "传送")

    def test_cache_is_selected_by_locale_and_resource_root(self):
        self.write_module({"button": {"en_US": {"string": "Teleport"}, "zh_CN": {"string": "传送"}}})
        with patch.object(self.lang, "_load_module", wraps=self.lang._load_module) as load:
            english = self.lang.patrol
            self.assertIs(self.lang.patrol, english)
            self.lang.locale = "zh-cn"
            self.assertEqual(self.lang.patrol.button, "传送")
            self.lang.locale = "EN-us"
            self.assertIs(self.lang.patrol, english)
            self.assertEqual(load.call_count, 2)
        other = self.root / "other"
        other.mkdir()
        (other / "patrol.json").write_text('{"button":{"en_US":{"string":"Other"}}}', encoding="utf-8")
        self.lang._lang_root = other
        self.assertEqual(self.lang.patrol.button, "Other")

    def test_missing_corrupt_wrong_shape_and_json5_files(self):
        self.assertIsNone(self.lang.missing.teleport_button)
        for index, text in enumerate(("{ broken", "[]", "null", "17", '{"button": 17}')):
            name = f"broken{index}"
            (self.root / f"{name}.json").write_text(text, encoding="utf-8")
            self.assertIsNone(getattr(self.lang, name).button)
        (self.root / "comments.json").write_text(
            '\ufeff{// 注释\n button: {en_US: {string: "Teleport",},},}', encoding="utf-8")
        self.assertEqual(self.lang.comments.button, "Teleport")
        self.assertIsNone(get_lang_module_value(self.lang, "missing", "button"))
        self.assertEqual(get_lang_module_value(None, "patrol", "button", "回退"), "回退")

    def test_patrol_matches_are_accepted_by_real_ocr_filter(self):
        import numpy as np
        from src.core.ocr import OCREngine
        self.write_module({
            "teleport_button": {"en_US": {"string": "Teleport"}},
            "custom_marker_panel": {"en_US": {"pattern": "^Custom [Mm]arker$"}},
        })
        # 只替换模型推理，保留 OCR 原有的结果解析与 match 过滤。
        model = Mock()
        model.ocr.return_value = [[
            [[[0, 0], [20, 0], [20, 10], [0, 10]], ["Teleport", .99]],
            [[[0, 20], [20, 20], [20, 30], [0, 30]], ["Custom Marker", .99]],
            [[[0, 40], [20, 40], [20, 50], [0, 50]], ["Other", .99]],
        ]]
        engine = OCREngine(assets_dir=self.root)
        frame = np.zeros((60, 60, 3), np.uint8)
        with patch.object(engine, "_get_model", return_value=model):
            self.assertEqual([box.name for box in engine.ocr(frame, match=self.lang.patrol.teleport_button)], ["Teleport"])
            self.assertEqual([box.name for box in engine.ocr(frame, match=self.lang.patrol.custom_marker_panel)], ["Custom Marker"])
        self.assertEqual(engine.status["last_call"], "ok")


if __name__ == "__main__":
    unittest.main()
