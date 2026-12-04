"""常驻扫描：边玩游戏边被动记录已访问奇波刷新点、特殊奇波、奇波蛋与 40m 蛋消失，
接入最新小地图 CNN + 3D 浮标距离 OCR 识别，并支持可选前台定时切人自动刷新（与巡航间隔通用）。
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
import sys
import threading
import time

from src.autopilot.scan_pulse import DEFAULT_INTERVAL_S, MIN_SWITCH_CD_S, parse_party_keys
from src.map.daily_patrol import (
    DailyPatrolStore,
    SCAN_RADIUS_METERS,
    load_patrol_points,
    map_identity,
)
from src.map.egg_vanish import LiveEggVanishTracker

logger = logging.getLogger(__name__)

SCAN_INTERVAL_SECONDS = 0.40
FLUSH_INTERVAL_SECONDS = 4.0
DEFAULT_POSE_ERROR_M = 8.0
TRAIL_STEP_METERS = 5.0
MAX_TRAIL_POINTS = 2000


def _tap_digit_key_win32(key: str) -> bool:
    """在游戏前台异步短按数字键 1~4（35ms），使用硬件扫描码兼容游戏输入。"""
    if sys.platform != 'win32' or key not in ('1', '2', '3', '4'):
        return False
    scan_map = {'1': 0x02, '2': 0x03, '3': 0x04, '4': 0x05}
    vk = ord(key)
    sc = scan_map[key]

    def _worker():
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.keybd_event(vk, sc, 0, 0)
            time.sleep(0.035)
            user32.keybd_event(vk, sc, 2, 0)  # KEYEVENTF_KEYUP
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True, name=f'persistent-refresh-{key}').start()
    return True


class PersistentScanner:
    """挂在 ManualObservationService 上的轻量实时扫描器（接入小地图 CNN + 3D 浮标 OCR + 覆盖轨迹 + 可选自动刷新）。"""

    def __init__(self, *, world, units_per_meter: float, data_root: str | Path,
                 assets_root: str | Path, load_active_eggs=None,
                 auto_refresh: bool = False, refresh_interval_s: float = DEFAULT_INTERVAL_S,
                 party_keys: tuple[str, ...] | str = ('1', '2', '3')):
        self.root = Path(data_root).resolve()
        self.assets_root = Path(assets_root).resolve()
        self.world = world
        self.map_id = map_identity(world)
        self.units = float(units_per_meter or 3.2768)
        self.radius_m = float(getattr(getattr(world, 'minimap', None), 'radius_m', 60.0) or 60.0)
        self._load_active_eggs = load_active_eggs
        self._last_scan = 0.0
        self._last_flush = 0.0
        self._last_visit_pos: tuple[float, float] | None = None
        self._dirty = False
        self._frame_seq = 0
        self.visited_count = 0
        self.sightings_count = 0
        self.eggs_count = 0
        self._trail: list[list[float]] = []

        # 可选自动刷新（与巡航 1/2/3 切人间隔通用；仅游戏前台生效）
        self._auto_refresh = bool(auto_refresh)
        self._refresh_interval_s = max(MIN_SWITCH_CD_S, float(refresh_interval_s or DEFAULT_INTERVAL_S))
        self._party_keys = parse_party_keys(party_keys)
        self._refresh_idx = 0
        self._last_refresh_at = 0.0

        self._catalog = load_patrol_points(world)
        self._patrol_store = DailyPatrolStore(
            self.root / 'special_kibo_outputs' / 'daily_patrol.json',
            radius_units=SCAN_RADIUS_METERS * self.units,
            route_config_version=f'daily-scan45-v3-units-{self.units:g}',
        )
        self._vanish = LiveEggVanishTracker(self.root, self.map_id, self.units)

        # 复用巡航同款 DiscoveryJournal，落盘到固定目录，viewer 自动聚合到发现页与地图。
        self._run_id = f'persistent_scan_{self.map_id}'
        self._out_dir = self.root / 'checkpoints' / 'short_full_patrol' / self._run_id
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._report: dict = {'run_id': self._run_id, 'map_id': self.map_id, 'special_discoveries': []}
        self._discoveries = None
        self._world_range = None
        self._init_discoveries()

    def set_auto_refresh(self, enabled: bool, *, interval_s: float | None = None,
                         party_keys: tuple[str, ...] | str | None = None) -> None:
        self._auto_refresh = bool(enabled)
        if interval_s is not None and math.isfinite(float(interval_s)):
            self._refresh_interval_s = max(MIN_SWITCH_CD_S, float(interval_s))
        if party_keys is not None:
            self._party_keys = parse_party_keys(party_keys)

    def trail(self) -> list[list[float]]:
        return list(self._trail)

    @property
    def discovery_snapshot(self):
        return getattr(self._discoveries, 'live_snapshot', None)

    def _init_discoveries(self) -> None:
        try:
            from src.image.actual_special_kibo import ActualSpecialKiboDetector
            from src.map.boss_sites import boss_sites
            from src.map.discovery_journal import DiscoveryJournal
            from src.map.fixed_sites import load_fixed_sites, merge_boss_sites
            from src.map.special_kibo_sightings import SpecialKiboSightings

            core8 = self.assets_root / 'special_kibo_core8_source.png'
            if not core8.is_file():
                core8 = self.root / 'assets' / 'map' / 'special_kibo_core8_source.png'
            fixed_catalog = load_fixed_sites(self.root, self.map_id)
            bosses = merge_boss_sites(boss_sites(self.map_id, self.world), fixed_catalog)
            # 保留 Boss 点位在特殊奇波查询库中（Boss 本身也可能刷新为特殊奇波），裸 Boss 头像由 CNN 排除
            sightings = SpecialKiboSightings(
                self._out_dir / 'special_icons',
                map_id=self.map_id,
                units_per_meter=self.units,
                radius_m=self.radius_m,
                candidates=list(self._catalog.points),
            )
            self._discoveries = DiscoveryJournal(
                detector=ActualSpecialKiboDetector(core8),
                sightings=sightings,
                egg_path=self._out_dir / 'eggs.json',
                boss_sites=bosses,
                fixed_catalog=fixed_catalog,
                map_id=self.map_id,
                units_per_meter=self.units,
                radius_m=self.radius_m,
                report=self._report,
                log=lambda msg: logger.debug('[PersistentScanner] %s', msg),
                ocr=None,
                discover_m=getattr(self.world.minimap, 'discover_m', None),
                max_range_m=getattr(self.world.minimap, 'forget_m', None),
                show_count=lambda count, _path: setattr(self, 'sightings_count', int(count)),
            )
            # 接入与巡航同款的 3D 浮标 + 2x 紧裁距离 OCR 探针（复用全局共享 OCR 单例，不另起进程）
            try:
                from src.core.ocr import get_ocr_engine
                from src.perception.world_range import WorldRangeProbe
                engine = get_ocr_engine()
                if engine is not None:
                    self._world_range = WorldRangeProbe(
                        lambda frame=None, box=None, threshold=0.0, log=False: engine.ocr(
                            frame=frame, box=box, threshold=threshold
                        )
                    )
            except Exception as exc:
                logger.debug('PersistentScanner WorldRangeProbe skipped: %s', exc)
                self._world_range = None
        except Exception as exc:
            logger.warning('PersistentScanner discovery init skipped: %s', exc)
            self._discoveries = None

    def observe(self, frame, stamp: float, position: tuple[float, float]) -> None:
        now = time.monotonic()
        # 0. 若开启自动刷新且处于游戏前台，按通用间隔切人刷新扫描
        if self._auto_refresh and (now - self._last_refresh_at) >= self._refresh_interval_s:
            key = self._party_keys[self._refresh_idx % len(self._party_keys)]
            self._refresh_idx = (self._refresh_idx + 1) % len(self._party_keys)
            if _tap_digit_key_win32(key):
                self._last_refresh_at = now

        if now - self._last_scan < SCAN_INTERVAL_SECONDS:
            return
        self._last_scan = now
        px, py = float(position[0]), float(position[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            return
        self._frame_seq += 1

        # 0b. 记录常驻扫描轨迹点用于地图绘制 60m / 90m 半透明实际覆盖
        if (not self._trail
                or math.hypot(px - self._trail[-1][0], py - self._trail[-1][1]) >= TRAIL_STEP_METERS * self.units):
            self._trail.append([round(px, 1), round(py, 1)])
            if len(self._trail) > MAX_TRAIL_POINTS:
                self._trail = self._trail[-MAX_TRAIL_POINTS:]

        # 1. 范围内奇波刷新点标绿（与自动巡航共用北京时间 04:00 分日进度）
        moved_enough = (self._last_visit_pos is None
                        or math.hypot(px - self._last_visit_pos[0], py - self._last_visit_pos[1]) >= 8.0 * self.units)
        if moved_enough:
            try:
                self._patrol_store.record_verified_position(
                    self.map_id,
                    self._catalog.points,
                    (px, py),
                    uncertainty=DEFAULT_POSE_ERROR_M * self.units,
                    evidence_id=f'persistent_scan:{int(time.time())}:{self._frame_seq}',
                )
                self._last_visit_pos = (px, py)
                snap = self._patrol_store.snapshot(self.map_id)
                self.visited_count = len(snap.get('confirmed', {}))
            except Exception as exc:
                logger.debug('PersistentScanner visit record failed: %s', exc)

        # 2. 特殊奇波 & 奇波蛋实时检测（小地图 CNN + 3D 浮标距离 OCR）
        detected_eggs: list[tuple[float, float]] = []
        if self._discoveries is not None and frame is not None:
            # 消费上一帧异步 3D 浮标 OCR 结果
            if self._world_range is not None:
                try:
                    for wr in self._world_range.drain():
                        accept = getattr(self._discoveries, 'accept_world_range', None)
                        if callable(accept):
                            accept(wr)
                except Exception as exc:
                    logger.debug('PersistentScanner world_range drain failed: %s', exc)
            prev_egg_len = len(self._discoveries.eggs)
            try:
                self._discoveries.capture(
                    frame,
                    force=True,
                    pose=(px, py),
                    pose_error=DEFAULT_POSE_ERROR_M * self.units,
                    pose_verified=True,
                    frame_stamp=stamp,
                    run_id=self._run_id,
                    route_id='persistent_scan',
                    frame_id=self._frame_seq,
                )
                self._dirty = True
                self.eggs_count = len(self._discoveries.eggs)
                for rec in self._discoveries.eggs[prev_egg_len:]:
                    est = rec.get('world_estimate') or rec.get('position')
                    if isinstance(est, (list, tuple)) and len(est) == 2:
                        detected_eggs.append((float(est[0]), float(est[1])))
            except Exception as exc:
                logger.debug('PersistentScanner capture failed: %s', exc)
            if self._world_range is not None:
                try:
                    self._world_range.submit(frame, dict(
                        captured_at=stamp,
                        frame_id=str(self._frame_seq),
                        run_id=self._run_id,
                        route_id='persistent_scan',
                        map_id=self.map_id,
                        icon_epoch=0,
                    ))
                except Exception as exc:
                    logger.debug('PersistentScanner world_range submit failed: %s', exc)

        # 3. 40m 范围内未扫到已知奇波蛋 -> 标记“已消失”
        if callable(self._load_active_eggs) and self._vanish.needs_reload():
            try:
                self._vanish.reload(self._load_active_eggs(self.map_id))
            except Exception as exc:
                logger.debug('PersistentScanner egg reload failed: %s', exc)
        try:
            self._vanish.observe((px, py), detected_eggs)
        except Exception as exc:
            logger.debug('PersistentScanner vanish check failed: %s', exc)

        # 4. 节流落盘（避免频繁写磁盘）
        if self._dirty and (now - self._last_flush) >= FLUSH_INTERVAL_SECONDS:
            self.flush()

    def stats(self) -> dict:
        return {
            'visited': self.visited_count,
            'sightings': self.sightings_count,
            'eggs': self.eggs_count,
            'vanished_eggs': self._vanish.marked_count,
        }

    def flush(self) -> None:
        self._last_flush = time.monotonic()
        self._dirty = False
        if self._discoveries is not None:
            try:
                self._discoveries.flush()
            except Exception as exc:
                logger.debug('PersistentScanner flush failed: %s', exc)

    def close(self) -> None:
        if self._world_range is not None:
            try:
                self._world_range.close()
            except Exception:
                pass
            self._world_range = None
        self.flush()
