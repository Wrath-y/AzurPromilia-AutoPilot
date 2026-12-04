"""普通线路到点动作；旧字段只在运行投影中兼容，不迁移用户库。"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re


KINDS = ('takeoff', 'land', 'ascend', 'descend', 'dismount', 'mount')
MAX_ACTIONS = 4096
_ID = re.compile(r'^[A-Za-z0-9_-]{1,80}$')


@dataclass(frozen=True)
class RouteAction:
    action_id: str
    kind: str
    seconds: float | None = None
    mode: str | None = None

    def to_dict(self):
        return dict(id=self.action_id, kind=self.kind,
                    **({'seconds': self.seconds} if self.seconds is not None else {}),
                    **({'mode': self.mode} if self.mode is not None else {}))


def validate_actions(raw, ids, remaining):
    if not isinstance(raw, list) or len(raw) > remaining:
        raise ValueError('动作须为列表，整条线路最多4096个动作。')
    actions = []
    for row in raw:
        if not isinstance(row, dict) or set(row) - {'id', 'kind', 'seconds', 'mode'}:
            raise ValueError('动作字段无效。')
        identity, kind = row.get('id'), row.get('kind')
        if not isinstance(identity, str) or not _ID.fullmatch(identity) or identity in ids:
            raise ValueError('动作ID无效或重复。')
        if kind not in KINDS:
            raise ValueError('当前仅支持起飞、落地、上升、下降、退出骑乘和骑乘动作。')
        seconds, mode = row.get('seconds'), row.get('mode')
        if kind in ('takeoff', 'dismount', 'mount'):
            if seconds is not None or mode is not None:
                raise ValueError('起飞、退出骑乘和骑乘动作不支持额外秒数或模式参数。')
        else:
            limit = 10. if kind == 'land' else 15.
            if (type(seconds) not in (int, float) or not math.isfinite(seconds)
                    or not 0 <= seconds <= limit or kind != 'land' and seconds == 0):
                raise ValueError(f'动作秒数须在{0 if kind == "land" else "大于0到"}～{limit:g}秒内。')
            seconds = float(seconds)
            if kind == 'land' and mode is not None or mode is not None and mode not in ('stop', 'smooth'):
                raise ValueError('只有上升和下降可选择停／不停。')
        ids.add(identity)
        actions.append(RouteAction(identity, kind, seconds, mode))
    return tuple(actions)


def legacy_projection(entries):
    """保留起飞、到点升降、下一地面段开始前落地的既有顺序。"""
    result = []
    airborne = False
    for index, entry in enumerate(entries):
        actions = []
        outgoing = entries[index + 1] if index + 1 < len(entries) else None
        if index == 0 and outgoing is not None and not outgoing.get('ground_arrival'):
            actions.append(dict(id=f'legacy-takeoff-{index}', kind='takeoff'))
            airborne = True
        if index and entry.get('ground_arrival') and outgoing is not None and not outgoing.get('ground_arrival'):
            actions.append(dict(id=f'legacy-takeoff-{index}', kind='takeoff'))
            airborne = True
        seconds = float(entry.get('altitude_seconds', 0.) or 0.)
        if seconds:
            actions.append(dict(id=f'legacy-vertical-{index}', kind='ascend' if seconds > 0 else 'descend',
                                seconds=abs(seconds), mode=entry.get('altitude_mode') or
                                ('smooth' if abs(seconds) <= 3 else 'stop')))
        if airborne and outgoing is not None and outgoing.get('ground_arrival'):
            actions.append(dict(id=f'legacy-land-{index}', kind='land',
                                seconds=float(outgoing.get('landing_seconds', 0.) or 0.)))
            airborne = False
        result.append(dict(entry, actions=actions, altitude_seconds=0., landing_seconds=0.))
        result[-1].pop('altitude_mode', None)
    return result


def signed_vertical(action):
    return float(action['seconds']) * (1. if action['kind'] == 'ascend' else -1.)
