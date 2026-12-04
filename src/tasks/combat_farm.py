"""自动刷怪（战斗循环）执行引擎与配置存储。

支持两种航点刷怪模式：
- orbit：聚集区转圈刷怪（按步进平缓转镜头 + 小步绕圈拉怪聚怪，同时循环执行自选战斗动作）；
- spot：定点刷怪（原地小幅扫视转向 + 循环执行自选战斗动作）。

自选可循环战斗动作支持：
- lmb：鼠标左键普攻
- e：E 技能
- r：R 技能
- f：F 拾取（可选）
- 1 / 2 / 3：切换角色（可选）
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from uuid import uuid4


VALID_FARM_MODES = ('orbit', 'spot')
VALID_FARM_ACTIONS = ('lmb', 'e', 'r', 'f', '1', '2', '3')
DEFAULT_FARM_ACTIONS = ('e', 'r', 'lmb', 'lmb', 'lmb')

DEFAULT_FARM_CONFIG = {
    'default_farm_seconds': 16.0,
    'default_actions': list(DEFAULT_FARM_ACTIONS),
    'lmb_interval_seconds': 0.18,
    'skill_tap_seconds': 0.06,
    'skill_after_delay': 0.22,
    'orbit_step_seconds': 0.48,
    'orbit_turn_pixels': 115,
    'spot_scan_pixels': 150,
    'pickup_at_end': False,
}

_FARM_LOCK = threading.RLock()


def normalize_farm_actions(raw) -> tuple[str, ...]:
    """将用户输入或配置中的战斗动作规范为受支持的循环序列。"""
    if raw is None:
        return DEFAULT_FARM_ACTIONS
    if isinstance(raw, str):
        tokens = [t.strip().lower() for t in raw.replace('，', ',').split(',') if t.strip()]
    elif isinstance(raw, (list, tuple)):
        tokens = [str(t).strip().lower() for t in raw if str(t).strip()]
    else:
        return DEFAULT_FARM_ACTIONS
    alias = {
        'lmb': 'lmb', 'left': 'lmb', 'click': 'lmb', 'mouse_left': 'lmb', 'attack': 'lmb', '左键': 'lmb', '普攻': 'lmb',
        'e': 'e', 'r': 'r', 'f': 'f', '1': '1', '2': '2', '3': '3',
    }
    cleaned = [alias[t] for t in tokens if t in alias and alias[t] in VALID_FARM_ACTIONS]
    return tuple(cleaned[:24]) if cleaned else DEFAULT_FARM_ACTIONS


@dataclass
class FarmResult:
    ok: bool
    mode: str
    target: str
    requested_seconds: float
    elapsed_seconds: float
    cycles: int
    actions_executed: int
    action_sequence: list[str] = field(default_factory=list)
    reason: str = ''


class FarmStore:
    """刷怪默认参数与历史记录存储。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.config_path = self.root / 'combat_farm_config.json'
        self.runs_path = self.root / 'combat_farm_runs.json'

    def load_config(self) -> dict:
        with _FARM_LOCK:
            cfg = deepcopy(DEFAULT_FARM_CONFIG)
            if self.config_path.is_file():
                try:
                    raw = json.loads(self.config_path.read_text(encoding='utf-8'))
                    if isinstance(raw, dict):
                        for k in DEFAULT_FARM_CONFIG:
                            if k in raw:
                                cfg[k] = raw[k]
                except Exception:
                    pass
            cfg['default_actions'] = list(normalize_farm_actions(cfg.get('default_actions')))
            return cfg

    def record_run(self, record: dict) -> None:
        with _FARM_LOCK:
            self.root.mkdir(parents=True, exist_ok=True)
            rows = []
            if self.runs_path.is_file():
                try:
                    raw = json.loads(self.runs_path.read_text(encoding='utf-8'))
                    if isinstance(raw, list):
                        rows = raw[-199:]
                except Exception:
                    rows = []
            entry = {
                'id': uuid4().hex[:12],
                'timestamp': datetime.now(timezone.utc).isoformat(),
                **record,
            }
            rows.append(entry)
            tmp = self.runs_path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(self.runs_path)


class _FarmGuardRejected(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _sleep_guarded(duration: float, *, deadline: float, check_guard, clock=time.perf_counter, sleeper=time.sleep) -> bool:
    end = min(deadline, clock() + max(0.0, float(duration)))
    while clock() < end:
        check_guard()
        rem = end - clock()
        if rem <= 0:
            break
        sleeper(min(0.04, rem))
    return clock() < deadline


def _dispatch_lmb(task, *, screen_guard) -> bool:
    if callable(screen_guard) and screen_guard() is False:
        return False
    click_rel = getattr(task, 'click_relative', None)
    if callable(click_rel):
        return click_rel(0.5, 0.5) is not False
    inter = getattr(task, '_interaction', None)
    inter_rel = getattr(inter, 'click_relative', None) if inter is not None else None
    if callable(inter_rel):
        return inter_rel(0.5, 0.5) is not False
    return False


def _latest_farm_frame(task):
    """取当前最新世界帧（优先复用刚抓的世界帧，否则非阻塞取一帧）；无截图能力返回 None。"""
    frame = getattr(task, '_patrol_last_world_frame', None)
    if frame is not None and getattr(frame, 'ndim', 0) == 3:
        return frame
    nxt = getattr(task, 'next_frame', None)
    if callable(nxt):
        try:
            f = nxt()
            if f is not None and getattr(f, 'ndim', 0) == 3:
                return f
        except Exception:
            pass
    return None


def _visual_aim_yaw(flight, cx: float, fw: int, *, deadzone: float = 85.0, gain: float = 0.36, cap: int = 260, screen_guard=None) -> bool:
    err = float(cx) - float(fw) * 0.5
    if abs(err) <= deadzone or not hasattr(flight, 'camera_yaw'):
        return True
    dx = int(round(max(-cap, min(cap, err * gain))))
    if not dx:
        return True
    return flight.camera_yaw(dx, screen_guard=screen_guard) is not False


def execute_farm_action(
    task,
    *,
    seconds: float,
    mode: str = 'orbit',
    actions=None,
    target: str = '',
    config: dict | None = None,
    screen_guard=None,
    clock=time.perf_counter,
    sleeper=time.sleep,
) -> FarmResult:
    """在当前航点执行可循环战斗动作（支持聚集区转圈 orbit 与定点 spot）。"""
    cfg = deepcopy(DEFAULT_FARM_CONFIG)
    if isinstance(config, dict):
        cfg.update(config)
    dur = max(0.5, float(seconds or cfg['default_farm_seconds']))
    eff_mode = mode if mode in VALID_FARM_MODES else 'orbit'
    seq = normalize_farm_actions(actions if actions else cfg.get('default_actions'))

    flight = getattr(task, '_flight', None)
    if flight is None:
        return FarmResult(False, eff_mode, target, dur, 0.0, 0, 0, list(seq), reason='no_flight_controller')

    def _guard():
        budget = getattr(task, '_patrol_budget', None)
        if callable(budget):
            budget()
        if callable(screen_guard) and screen_guard() is False:
            raise _FarmGuardRejected('screen_guard_rejected')

    lmb_interval = max(0.06, float(cfg.get('lmb_interval_seconds', 0.18)))
    skill_tap = max(0.03, float(cfg.get('skill_tap_seconds', 0.06)))
    skill_delay = max(0.06, float(cfg.get('skill_after_delay', 0.22)))
    orbit_step = max(0.15, float(cfg.get('orbit_step_seconds', 0.48)))
    orbit_yaw = int(cfg.get('orbit_turn_pixels', 115))
    spot_yaw = int(cfg.get('spot_scan_pixels', 150))

    started = clock()
    deadline = started + dur
    cycles = 0
    executed = 0

    try:
        from src.perception.combat_target import detect_enemy_hp_bars, detect_kibo_nameplates
    except Exception:
        detect_enemy_hp_bars = detect_kibo_nameplates = None

    in_combat = False
    last_hp_seen = -1.0
    last_hp_width = None
    last_hp_change = started

    try:
        flight.release_all()
        while clock() < deadline:
            _guard()
            now = clock()
            frame = _latest_farm_frame(task)
            hps = detect_enemy_hp_bars(frame) if (frame is not None and detect_enemy_hp_bars is not None) else []
            nps = detect_kibo_nameplates(frame) if (not hps and frame is not None and detect_kibo_nameplates is not None) else []
            fw = int(frame.shape[1]) if frame is not None else 1920

            # 1. 视觉闭环索敌与血条追踪（优先红血条 -> 次选青蓝环 -> 失血条 1.8s 后退扫视复核 -> 常规扫图走位）
            if hps:
                hp = hps[0]
                in_combat = True
                last_hp_seen = now
                if last_hp_width is None or abs(hp.width - last_hp_width) >= 3:
                    last_hp_width = hp.width
                    last_hp_change = now
                if not _visual_aim_yaw(flight, hp.cx, fw, deadzone=90.0, gain=0.35, screen_guard=screen_guard):
                    raise _FarmGuardRejected('input_rejected')
                # 血条超过 2.5s 无变化：可能被地形/高度差挡住，侧移一小步绕开
                if (now - last_hp_change) >= 2.5:
                    side_key = 'A' if (cycles % 2 == 0) else 'D'
                    step_dur = min(0.35, max(0.0, deadline - clock()))
                    if step_dur >= 0.08:
                        if flight.start_direction(side_key, screen_guard=screen_guard) is False:
                            raise _FarmGuardRejected('input_rejected')
                        try:
                            _sleep_guarded(step_dur, deadline=deadline, check_guard=_guard, clock=clock, sleeper=sleeper)
                        finally:
                            flight.stop_direction()
                    last_hp_change = clock()
            elif nps:
                np_hit = nps[0]
                in_combat = False
                last_hp_width = None
                if not _visual_aim_yaw(flight, np_hit.cx, fw, deadzone=80.0, gain=0.38, screen_guard=screen_guard):
                    raise _FarmGuardRejected('input_rejected')
                # 远处小名牌（青蓝环直径 < 30px）：对准后往前靠近半步再开打
                if np_hit.diameter < 30.0:
                    step_dur = min(0.45, max(0.0, deadline - clock()))
                    if step_dur >= 0.08:
                        if flight.start_direction('W', screen_guard=screen_guard) is False:
                            raise _FarmGuardRejected('input_rejected')
                        try:
                            _sleep_guarded(step_dur, deadline=deadline, check_guard=_guard, clock=clock, sleeper=sleeper)
                        finally:
                            flight.stop_direction()
            elif in_combat and (now - last_hp_seen) <= 1.8:
                # 血条刚消失：可能是贴脸跑到角色背后，轻退一小步 + 横扫视角复核，不立刻判死
                back_dur = min(0.25, max(0.0, deadline - clock()))
                if back_dur >= 0.08:
                    if flight.start_direction('S', screen_guard=screen_guard) is False:
                        raise _FarmGuardRejected('input_rejected')
                    try:
                        _sleep_guarded(back_dur, deadline=deadline, check_guard=_guard, clock=clock, sleeper=sleeper)
                    finally:
                        flight.stop_direction()
                if hasattr(flight, 'camera_yaw'):
                    if flight.camera_yaw(180, screen_guard=screen_guard) is False:
                        raise _FarmGuardRejected('input_rejected')
            else:
                in_combat = False
                last_hp_width = None
                # 未见目标：聚集区做小圈环绕扫视，定点做轻微左右扫视
                if eff_mode == 'orbit':
                    if hasattr(flight, 'camera_yaw'):
                        if flight.camera_yaw(orbit_yaw, screen_guard=screen_guard) is False:
                            raise _FarmGuardRejected('input_rejected')
                    step_dur = min(orbit_step, max(0.0, deadline - clock()))
                    if step_dur >= 0.08:
                        move_key = 'W' if (cycles % 3 != 2) else 'A'
                        if flight.start_direction(move_key, screen_guard=screen_guard) is False:
                            raise _FarmGuardRejected('input_rejected')
                        try:
                            _sleep_guarded(step_dur, deadline=deadline, check_guard=_guard, clock=clock, sleeper=sleeper)
                        finally:
                            flight.stop_direction()
                else:
                    if cycles > 0 and hasattr(flight, 'camera_yaw'):
                        direction = 1 if (cycles % 2 == 1) else -1
                        if flight.camera_yaw(direction * spot_yaw, screen_guard=screen_guard) is False:
                            raise _FarmGuardRejected('input_rejected')

            # 2. 按用户选定顺序循环执行战斗动作（lmb / e / r / f / 1 / 2 / 3）
            for act in seq:
                if clock() >= deadline:
                    break
                _guard()
                if act == 'lmb':
                    if not _dispatch_lmb(task, screen_guard=screen_guard):
                        raise _FarmGuardRejected('input_rejected')
                    executed += 1
                    _sleep_guarded(lmb_interval, deadline=deadline, check_guard=_guard, clock=clock, sleeper=sleeper)
                else:
                    if flight.hold(act, skill_tap, screen_guard=screen_guard) is False:
                        raise _FarmGuardRejected('input_rejected')
                    executed += 1
                    _sleep_guarded(skill_delay, deadline=deadline, check_guard=_guard, clock=clock, sleeper=sleeper)
            cycles += 1

        if cfg.get('pickup_at_end'):
            _guard()
            if flight.hold('f', skill_tap, screen_guard=screen_guard) is False:
                raise _FarmGuardRejected('input_rejected')
    except _FarmGuardRejected as exc:
        return FarmResult(
            ok=False,
            mode=eff_mode,
            target=target,
            requested_seconds=dur,
            elapsed_seconds=round(max(0.0, clock() - started), 2),
            cycles=cycles,
            actions_executed=executed,
            action_sequence=list(seq),
            reason=exc.reason,
        )
    finally:
        flight.release_all()

    return FarmResult(
        ok=True,
        mode=eff_mode,
        target=target,
        requested_seconds=dur,
        elapsed_seconds=round(max(0.0, clock() - started), 2),
        cycles=cycles,
        actions_executed=executed,
        action_sequence=list(seq),
    )
