"""按键解析只读取用户覆盖，未配置的按键保持原值。"""

from collections.abc import Mapping

# 仅描述通用动作与出厂键的对应关系，不作为用户配置的默认内容写盘。
DEFAULT_COMMON_KEYS = {
    "Interact Key": "f",
    "Backpack Key": "b",
    "Map Key": "m",
    "Jump Key": "space",
}
type_to_key_map = {"common": DEFAULT_COMMON_KEYS}


class KeyConfigManager:
    """轻量映射视图：使用时读取配置，保留配置对象的后续修改。"""

    def __init__(self, key_config: Mapping | None = None):
        self.key_config = key_config if key_config is not None else {}

    def resolve_key(self, key: str, key_type: str = "common") -> str:
        group = type_to_key_map.get(key_type, {})
        action = next((action for action, default in group.items() if default == key), None)
        return key if action is None else self.key_config.get(action, key)
