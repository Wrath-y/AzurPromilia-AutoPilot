"""主界面唯一识别数据；无页面注册或导航状态。"""

import cv2
import numpy as np

from src.data.feature_list import FeatureList


MAIN_HUD_FEATURE = FeatureList.char_button


def main_hud_white_mask(frame):
    """保留低饱和亮色像素，2×2 闭运算补齐字形；白色命中不反转。"""
    white = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                        (0, 0, 200), (180, 50, 255))
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)
