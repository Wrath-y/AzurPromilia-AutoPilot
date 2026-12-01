"""脚本鼠标操作避让原生巡航 HUD；坐标均为物理客户区像素。"""
from __future__ import annotations


def hud_path_blocked(hwnd, start, end=None):
    from skibo.patrol_hud import active_client_rect
    rect = active_client_rect(hwnd)
    if rect is None:
        return False
    x, y, width, height = rect
    ax, ay = start
    bx, by = end if end is not None else start
    # 线段与闭合矩形相交；边界也避让，避免光标栅格化落到 HUD。
    low, high = 0., 1.
    for origin, delta, lower, upper in ((ax, bx-ax, x, x+width),
                                         (ay, by-ay, y, y+height)):
        if delta == 0:
            if origin < lower or origin > upper:
                return False
            continue
        first, last = sorted(((lower-origin)/delta, (upper-origin)/delta))
        low, high = max(low, first), min(high, last)
        if low > high:
            return False
    return True
