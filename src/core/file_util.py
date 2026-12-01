"""自研文件与 JSON 工具库（替换 ok.util.file.*）。"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

try:
    import json5
except ImportError:
    json5 = json  # type: ignore[assignment]


# Bounded stripes serialize same-path replace on Windows (concurrent rename
# can otherwise transiently fail with access denied even with unique temps).
_REPLACE_LOCKS = tuple(threading.Lock() for _ in range(64))


class JsonReadError(OSError):
    """An existing JSON file could not be read; never treat it as missing."""


def get_relative_path(*paths: str) -> str:
    joined = os.path.join(*paths) if paths else ""
    if os.path.isabs(joined):
        return joined
    return os.path.abspath(os.path.join(os.getcwd(), joined))


def read_json_file(file_path: str, default: Any = None, *, strict: bool = False) -> Any:
    """JSON/JSON5 reader; strict distinguishes missing from damaged data."""
    path = Path(file_path)
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default if default is not None else {}
    except Exception as exc:
        if strict:
            raise JsonReadError(f"无法读取 JSON {path}：{exc}") from exc
        return default if default is not None else {}
    try:
        try:
            return json5.loads(content)
        except Exception:
            return json.loads(content)
    except Exception as exc:
        if strict:
            raise JsonReadError(f"JSON 格式无效 {path}：{exc}") from exc
        return default if default is not None else {}


def atomic_write_json(file_path: str | Path, data: Any, indent: int = 2) -> None:
    """Unique same-directory temp + fsync + replace; raise OSError on failure.

    Concurrent independent writers are last-successful-replace-wins, never a
    shared-temp race. Does not promise cross-process read/modify/write merging.
    """
    path = Path(file_path)
    tmp_path = None
    try:
        payload = json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            tmp_path = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        identity = os.path.normcase(os.path.abspath(path))
        with _REPLACE_LOCKS[hash(identity) % len(_REPLACE_LOCKS)]:
            os.replace(tmp_path, path)
    except Exception as exc:
        raise OSError(f"无法保存 JSON {path}：{exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def write_json_file(file_path: str, data: Any, indent: int = 2) -> bool:
    """Compatibility bool wrapper; failure is also visible in logs."""
    try:
        # Compatibility callers include configuration migrations. Never let a
        # permissive read's fallback silently replace an existing damaged file.
        read_json_file(file_path, strict=True)
        atomic_write_json(file_path, data, indent)
        return True
    except OSError:
        logging.getLogger(__name__).exception("JSON save failed: %s", file_path)
        return False
