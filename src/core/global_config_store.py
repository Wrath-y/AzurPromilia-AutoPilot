"""共享配置按物理文件定位，按需读取；读取本身不创建用户文件。"""

from __future__ import annotations

import threading
from pathlib import Path

from src.core.config import Config, ConfigOption

KEY_CONFIG_NAME = "Game Hotkey Config"
ENSURE_MAIN_ONCE_ACTION_SLEEP_NAME = "Ensure Main Once Action Sleep"

# 默认键位由 KeyConfigManager 负责，配置只保存用户实际提供的覆盖项。
key_config_option = ConfigOption(KEY_CONFIG_NAME, {}, description="游戏内快捷键配置")
ensure_main_once_action_sleep_option = ConfigOption(
    ENSURE_MAIN_ONCE_ACTION_SLEEP_NAME,
    {"SingleActionWithDelay": 1.5},
    description="主界面单次动作后延迟",
)
GLOBAL_CONFIG_OPTIONS = [key_config_option, ensure_main_once_action_sleep_option]
_LOCK = threading.RLock()
_CONFIGS: dict[Path, Config] = {}


def _config_path(root: Path, name: str) -> Path:
    # resolve 合并链接目录，Path 在 Windows 上也会合并大小写别名。
    return (root / "configs" / f"{name}.json").resolve()


def get_global_config(name: str, *, data_root=None) -> Config:
    """按名称读取；也允许用当前目录已加载配置的键定位配置。"""
    root = Path.cwd() if data_root is None else Path(data_root)
    with _LOCK:
        options = {option.name: option for option in GLOBAL_CONFIG_OPTIONS}
        option = options.get(name)
        if option is not None:
            path = _config_path(root, name)
            if path not in _CONFIGS:
                _CONFIGS[path] = Config(str(path), option.default_config, validator=option.validator)
            return _CONFIGS[path]
        for option in GLOBAL_CONFIG_OPTIONS:
            config = _CONFIGS.get(_config_path(root, option.name))
            if config is not None and name in config:
                return config
    raise RuntimeError(f"找不到配置 {name}")


def get_all_visible_configs(*, data_root=None):
    """按名称排序的 (名称, 配置, 描述)；显式根目录与任务使用相同定位。"""
    return [(option.name, get_global_config(option.name, data_root=data_root), option)
            for option in sorted(GLOBAL_CONFIG_OPTIONS, key=lambda option: option.name)
            if not option.name.startswith("_")]
