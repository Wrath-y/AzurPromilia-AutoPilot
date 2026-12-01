"""HUD 专用源帧定位窗口，不参与导航估计、位置确认或配置写入。"""
import math


def remember_source_fix(task, position, captured_at, *, source):
    route_id = getattr(task, '_patrol_active_route_id', None)
    if route_id is None or not isinstance(position, (tuple, list)) or len(position) != 2:
        return
    values = (*position, captured_at)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values):
        return
    rows = getattr(task, '_hud_source_fixes', ())
    rows = tuple(row for row in rows if row['route_id'] == str(route_id))
    if rows and captured_at - rows[-1]['captured_at'] < .4:
        return
    row = dict(route_id=str(route_id), captured_at=float(captured_at),
               x=float(position[0]), y=float(position[1]), source=source)
    task._hud_source_fixes = (*rows[-7:], row)
