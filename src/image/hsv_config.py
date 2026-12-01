"""页面文字掩膜与主界面白核心共用的 OpenCV HSV 范围。"""

from enum import Enum


class HSVRange(tuple, Enum):
    """每项可直接迭代为 (下界, 上界)，同时支持按名称取得成员。"""

    WHITE = (((0, 0, 200), (180, 50, 255)),)
