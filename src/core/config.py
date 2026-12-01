"""自研配置存储与描述定义（替换 ok.util.config.Config 与 ok.ConfigOption）。"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Any

from src.core.file_util import JsonReadError, read_json_file, write_json_file


@dataclass
class ConfigOption:
    name: str
    default_config: dict[str, Any]
    description: str = ""
    icon: Any = None
    validator: Any = None


class Config(dict):
    """Auto-save dict. Damaged user data is read-only until explicitly repaired.

    Save failure raises OSError and autosave mutations roll back in memory, so
    callers cannot mistake a failed persistence operation for success.
    """

    def __init__(self, name_or_path: str, default_data: dict[str, Any] | None = None,
                 auto_save: bool = True, validator: Any = None):
        super().__init__()
        name_or_path = os.fspath(name_or_path)
        self.file_path = (os.path.join("configs", f"{name_or_path}.json")
                          if not name_or_path.endswith(".json") else name_or_path)
        self.auto_save = auto_save
        self.validator = validator
        self._lock = threading.RLock()
        self._defaults = dict(default_data or {})
        self.load_error: str | None = None
        self.save_error: str | None = None
        self._load(self._defaults)

    def _load(self, default_data):
        try:
            data = read_json_file(self.file_path, default={}, strict=True)
            if not isinstance(data, dict):
                raise JsonReadError(f"配置必须是对象：{self.file_path}")
        except JsonReadError as exc:
            self.load_error = str(exc)
            logging.getLogger(__name__).error("%s; original file preserved", exc)
            data = {}
        self.loaded_keys = frozenset(data)
        merged = dict(default_data)
        merged.update(data)
        super().update(merged)

    def save(self) -> bool:
        with self._lock:
            try:
                if self.load_error:
                    raise OSError(f"配置受保护，未写入：{self.load_error}")
                # Protect external corruption occurring since construction, too.
                existing = read_json_file(self.file_path, default={}, strict=True)
                if not isinstance(existing, dict):
                    raise JsonReadError(f"配置必须是对象：{self.file_path}")
                if not write_json_file(self.file_path, dict(self)):
                    raise OSError(f"配置保存失败：{self.file_path}")
                self.save_error = None
                return True
            except OSError as exc:
                self.save_error = str(exc)
                raise

    save_file = save

    def _mutate(self, operation, *args, **kwargs):
        with self._lock:
            before = dict(self)
            try:
                result = operation(*args, **kwargs)
                if self.auto_save:
                    self.save()
                return result
            except Exception:
                super().clear()
                super().update(before)
                raise

    def __setitem__(self, key, value):
        return self._mutate(super().__setitem__, key, value)

    def __delitem__(self, key):
        return self._mutate(super().__delitem__, key)

    def update(self, *args, **kwargs):
        return self._mutate(super().update, *args, **kwargs)

    def pop(self, *args, **kwargs):
        return self._mutate(super().pop, *args, **kwargs)

    def popitem(self):
        return self._mutate(super().popitem)

    def clear(self):
        return self._mutate(super().clear)

    def setdefault(self, key, default=None):
        with self._lock:
            if key in self:
                return self[key]
            self[key] = default
            return default

    def __ior__(self, other):
        self.update(other)
        return self

    def reset_to_default(self):
        def reset():
            super(Config, self).clear()
            super(Config, self).update(self._defaults)
        self._mutate(reset)
