"""按语言选择 OCR 文本；属性与 matcher 入口共用解析规则。"""

import re
from enum import Enum
from pathlib import Path
from typing import Any

import json5

from ._lang_typed import _LangAccessorTyped

ACTIVE_LOCALES_CONFIG = dict.fromkeys(
    ("zh_CN", "zh_TW", "en_US", "ja_JP", "ko_KR", "es_ES"), True
)
DEFAULT_LOCALE = "zh_CN"
SUPPORTED_LOCALES = tuple(code for code, active in ACTIVE_LOCALES_CONFIG.items() if active)
LocaleCode = Enum("LocaleCode", {code: code for code in SUPPORTED_LOCALES}, type=str)
_LOCALE_ALIASES = {code.casefold(): code for code in SUPPORTED_LOCALES}


def get_supported_locales() -> tuple[str, ...]:
    return SUPPORTED_LOCALES


def normalize_locale(locale: str | Enum | None) -> str:
    """接受枚举、大小写和连字符别名；未知代码使用简体中文。"""
    value = locale.value if isinstance(locale, Enum) else locale
    return _LOCALE_ALIASES.get(str(value).replace("-", "_").casefold(), DEFAULT_LOCALE)


def _resolve(value: Any, *, matcher=False):
    """属性优先文本，matcher 优先正则；空值规则沿用各入口的合同。"""
    data = value._data if isinstance(value, LangNode) else value
    if not isinstance(data, dict):
        return data if not matcher or isinstance(data, str) else None
    fields = ("pattern", "string", "terms") if matcher else ("string", "pattern", "terms")
    for field in fields:
        selected = data.get(field)
        if (bool(selected) if matcher else selected is not None):
            if field != "pattern":
                return selected
            try:
                return re.compile(selected)
            except (TypeError, ValueError, re.error):
                return None
    if matcher:
        return value if isinstance(value, LangNode) else None
    return LangNode(data)


class LangNode:
    """可嵌套访问的语言节点，保留原始字段与显式 matcher 转换。"""

    def __init__(self, data: dict | None):
        self._data = data if isinstance(data, dict) else {}

    @property
    def string(self):
        return self._data.get("string")

    @property
    def pattern(self):
        return self._data.get("pattern")

    @property
    def terms(self):
        return self._data.get("terms")

    def __getattr__(self, item):
        if item.startswith("_"):
            raise AttributeError(item)
        return _resolve(self._data.get(item))

    def __getitem__(self, item):
        return _resolve(self._data[item])

    def as_matcher(self):
        return build_matcher(self)

    def __str__(self):
        matched = self.as_matcher()
        if matched is self or matched is None:
            return f"<LangNode {self._data}>"
        return matched.pattern if isinstance(matched, re.Pattern) else str(matched)

    __repr__ = __str__


class LangModule(LangNode):
    """选定语言后的模块；get 保留 matcher 优先的安全读取合同。"""

    def get(self, item, fallback=None):
        value = self._data.get(item)
        if value is None:
            return fallback
        return build_matcher(LangNode(value)) if isinstance(value, dict) else value


class LangAccessor(_LangAccessorTyped):
    """惰性读取模块，缓存同时区分资源根、模块名与当前语言。"""

    def __init__(self, locale: str | None = None):
        self.locale = normalize_locale(locale)
        self._lang_root = Path(__file__).resolve().parents[3] / "assets" / "lang"
        self._cache: dict[tuple[Path, str, str], LangModule] = {}

    def __getattr__(self, module_name: str) -> LangModule:
        if module_name.startswith("_"):
            raise AttributeError(module_name)
        locale = normalize_locale(self.locale)
        cache_key = (Path(self._lang_root).resolve(), locale, module_name)
        if cache_key not in self._cache:
            self._cache[cache_key] = LangModule(self._load_module(module_name, locale))
        return self._cache[cache_key]

    def _load_module(self, module_name: str, locale=None) -> dict:
        if not module_name.isidentifier():
            return {}
        try:
            with (Path(self._lang_root) / f"{module_name}.json").open(encoding="utf-8-sig") as stream:
                raw = json5.load(stream)
        except (OSError, ValueError, TypeError, RecursionError):
            return {}
        if not isinstance(raw, dict):
            return {}
        locale = normalize_locale(self.locale if locale is None else locale)
        resolved = {}
        for item, translations in raw.items():
            if not isinstance(translations, dict):
                continue
            # 只把已知别名归一，未知标签仍可作为最后的可用语言。
            choices = {
                _LOCALE_ALIASES.get(str(code).replace("-", "_").casefold(), code): value
                for code, value in translations.items()
            }
            order = (locale, DEFAULT_LOCALE, *choices)
            resolved[item] = next((choices[code] for code in order
                                   if choices.get(code) is not None), None)
        return resolved


def build_matcher(node: Any):
    """正则 → 文本 → 词表；保留空 LangNode 自身作为兜底。"""
    return _resolve(node, matcher=True)


def get_lang_accessor(obj_or_locale: Any = None) -> LangAccessor:
    """支持语言代码、枚举及任务的 executor.locale（含 name() 对象）。"""
    if isinstance(obj_or_locale, (str, Enum)) or obj_or_locale is None:
        return LangAccessor(obj_or_locale)
    try:
        source = getattr(obj_or_locale, "executor", None) or obj_or_locale
        locale = getattr(source, "locale", None)
        if locale is not None and not isinstance(locale, (str, Enum)):
            name = getattr(locale, "name", None)
            locale = (name() if callable(name) else name) or str(locale)
        return LangAccessor(locale)
    except Exception:
        return LangAccessor()


def get_lang_module_value(lang_accessor: Any, module_name: str, item: str, fallback=None):
    """安全读取模块；缺项、坏正则或访问异常时返回调用方的回退值。"""
    try:
        value = getattr(lang_accessor, module_name).get(item, fallback)
        return fallback if value is None else value
    except Exception:
        return fallback


__all__ = [
    "ACTIVE_LOCALES_CONFIG", "DEFAULT_LOCALE", "LangAccessor", "LangModule",
    "LangNode", "LocaleCode", "SUPPORTED_LOCALES", "build_matcher",
    "get_lang_accessor", "get_lang_module_value", "get_supported_locales",
    "normalize_locale",
]
