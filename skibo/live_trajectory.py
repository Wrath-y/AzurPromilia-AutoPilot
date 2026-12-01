"""巡航显示的只读增量流：只读已提交轨迹，不持控制/观测锁、不复制整份报告。"""
from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from uuid import uuid4

CONTRACT = 'patrol-observation-v1'
PROJECTION = 'trajectory-shape-v1'
WINDOW_POINTS = 8192
PAGE_POINTS = 512
POLL_MS = 750


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def trace_metadata(task, kind, captured_at, label=None, supplied=None):
    """只补标量身份；不取截图、不定位、不触碰控制或发现资格。"""
    report = getattr(task, '_first_report', {})
    output = getattr(task, '_first_out', None)
    data = dict(observation_version=1, run_id=Path(output).name if output is not None else None,
                map_id=getattr(task, '_patrol_map_id', None) or report.get('map_id'),
                route_id=getattr(task, '_patrol_active_route_id', None),
                pause_epoch=getattr(task, '_paused_total', None), capture_clock='perf_counter')
    if kind == 'input_track_fix':
        data.update(source='input_track_sift', capture_role='native_frame', frame_clock='perf_counter',
                    frame_timestamp=captured_at)
        display = getattr(task, '_input_track_display', None)
        fix = getattr(display, 'latest', None)
        if fix is not None and getattr(fix, 'stamp', None) == captured_at:
            data['phase'] = getattr(fix, 'phase', None)
    else:
        data.update(source='fused_estimate' if str(label or '').startswith('autopilot:') else
                    'navigation_estimate' if kind == 'estimated' else 'verified_observation',
                    capture_role='estimate_publish' if kind == 'estimated' else 'observation_frame')
    data.update(supplied or {})
    return {key: value for key, value in data.items() if value is not None}


def runner_metadata(runner, now, state):
    """普通巡航发布点的元数据钩子；融合坐标仍保留估计来源和估计时钟。"""
    task = runner.task
    data = trace_metadata(task, 'estimated', now, 'autopilot:')
    data.update(phase=runner.brain.phase, anchor_epoch=getattr(runner, '_reanchors', 0),
                resume_epoch=getattr(runner, '_resumed_at', None),
                holding=state.holding, speed_world=state.speed,
                estimate_timestamp=now, estimate_clock='perf_counter')
    frame = getattr(runner, '_display_source_frame', None)
    if frame is not None:
        data.update(frame)
    return {key: value for key, value in data.items() if value is not None}


def trajectory_sweep(report, points):
    """扫掠只是显示几何；输入轨不能借此写入实际覆盖或今日访问。"""
    kinds = {point.get('kind') for point in points}
    native = 'input_track_fix' in kinds
    estimated = 'estimated' in kinds
    radius = (report.get('daily_progress') or {}).get('radius_units')
    units = report.get('units_per_meter')
    if not finite(units) or units <= 0:
        units = None
    if (not finite(radius) or radius <= 0) and native and units is not None:
        radius = 45. * units
    if not finite(radius) or radius <= 0:
        return None
    return dict(radius_units=radius, radius_m=radius / units if units is not None else None,
                mode='mixed' if native and estimated else 'observation' if native else 'estimated',
                actual_coverage_eligible=False, daily_visits_eligible=False,
                note='融合估计与输入轨观测分别扫掠；输入轨不计实际覆盖或今日访问' if native and estimated else
                     '输入轨观测扫掠示意；不计实际覆盖或今日访问' if native else
                     '融合估计轨迹的扫掠示意；显示去齿不改变覆盖记录')


def single_route(report):
    """旧报告仅在已保存清单明确只有一条路线时补归属，不把当前路线盖到历史。"""
    ids = (report.get('route_source') or {}).get('route_ids')
    if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], str):
        return ids[0]
    return None


class PatrolObservationStream:
    """源列表本身保留原始点；本层只暴露尾部有界窗口，每次切片至多512行。

    生产者先构造完整行再append，发布后不改行。读取只依赖CPython列表的有界
    切片与引用交换，不进入AA writer/report/输入轨owner的任何锁。锁仅串行化
    REST读者，控制线程从不访问本对象。来源更换会产生新版本身份，迟到页不能混入。
    """
    def __init__(self, capacity=WINDOW_POINTS):
        self.capacity = max(1, min(WINDOW_POINTS, int(capacity)))
        self._lock = threading.Lock()
        self._identity = None
        self._report = self._rows = None
        self._stream = None

    def read(self, task, *, running=False, paused=False, recording=False, map_id,
             stream_id=None, after=0, limit=PAGE_POINTS):
        if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= PAGE_POINTS:
            raise ValueError('增量游标或分页大小无效')
        empty = dict(contract=CONTRACT, projection_version=PROJECTION, map_id=map_id,
                     stream_id=None, run_id=None, state='unavailable', points=[], reset=True,
                     first_seq=0, last_seq=0, next_seq=0, more=False, truncated=False,
                     truncated_before_seq=0, discontinuity=None, poll_after_ms=POLL_MS,
                     sweep=None)
        report = getattr(task, '_first_report', None)
        output = getattr(task, '_first_out', None)
        rows = report.get('trajectory') if isinstance(report, dict) else None
        if (not isinstance(rows, list) or output is None or report.get('map_id') != map_id
                or recording):
            return empty
        run_id = Path(output).name
        with self._lock:
            identity = (id(task), id(report), id(rows), run_id, map_id)
            if self._identity != identity:
                self._identity, self._report, self._rows = identity, report, rows
                self._stream = uuid4().hex
            stream = self._stream
            total = len(rows)
            floor = max(0, total - self.capacity)
            reset = stream_id != stream or after < floor or after > total
            start = floor if reset else after
            end = min(total, start + limit)
            # 前一行只用于断段判定，绝不再次返回/重复计数；切片不遍历全轨迹。
            begin = max(floor, start - 1)
            page = rows[begin:end]
            if (getattr(task, '_first_report', None) is not report or report.get('trajectory') is not rows
                    or getattr(task, '_first_out', None) != output or report.get('map_id') != map_id):
                return empty
            from viewer.data import display_trajectory
            points = []
            route_id = single_route(report)
            for index, row in enumerate(page, begin + 1):
                if isinstance(row, dict):
                    points.append(dict(row, seq=index))
                else:
                    points.append(row)
            points = display_trajectory(points, map_id, run_id=run_id, route_id=route_id)
            points = [point for point in points if point['seq'] > start]
            gap = None
            if reset:
                reason = 'retention' if floor else 'identity' if stream_id else 'start'
                gap = dict(reason=reason, from_seq=after + 1, to_seq=start)
                if points:
                    point = points[0] = dict(points[0], break_before=True)
                    point['break_reasons'] = list(dict.fromkeys([*point.get('break_reasons', []), reason]))
            finalized = report.get('finalized') is True
            exit_event = getattr(task, 'exit_event', None)
            stopped = (not running and not paused or exit_event is not None and exit_event.is_set()
                       or getattr(task, '_patrol_interrupted', False))
            state = 'finalized' if finalized else 'paused' if paused else 'stopped' if stopped else 'running'
            last = rows[total - 1] if total else None
            stamp = last.get('timestamp') if isinstance(last, dict) else None
            if state == 'running' and finite(stamp) and time.time() - stamp > 2.:
                state = 'stale'
            # sweep只看有界已提交行；不获取巨量WS快照或发现/访问数据。
            kinds = [point for point in points if point.get('kind') != 'verified']
            if not kinds and isinstance(last, dict):
                kinds = [last]
            return dict(empty, stream_id=stream, run_id=run_id, state=state, points=points,
                        reset=reset, first_seq=floor + 1 if total else 0, last_seq=total, next_seq=end,
                        more=end < total, truncated=floor > 0, truncated_before_seq=floor,
                        discontinuity=gap, sweep=trajectory_sweep(report, kinds))
