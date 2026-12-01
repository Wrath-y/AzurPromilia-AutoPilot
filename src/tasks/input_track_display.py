"""输入轨只读显示槽。采样线程交换最新引用；不发输入、不刷盘、不触发 UI 信号。"""
from __future__ import annotations

import math
import time
import uuid


class InputTrackDisplay:
    def __init__(self, task, replay):
        self.report = getattr(task, '_first_report', None)
        self.run_out = getattr(task, '_first_out', None)
        self.run_id = getattr(self.run_out, 'name', None)
        self.pose_token = uuid.uuid4().hex
        self.map_id = getattr(task, '_patrol_map_id', None)
        self.route_id = getattr(task, '_patrol_active_route_id', None)
        self.replay = replay
        self.pause_generation = getattr(task, '_paused_total', None)
        self.wall_offset = time.time() - time.perf_counter()
        self.latest = None
        self.owner = None
        self.focus_lost = False

    def project(self, task, running):
        fix, owner, report = self.latest, self.owner, self.report
        if (not running or fix is None or owner is None or self.focus_lost
                or owner.error is not None or self.replay.get('status') != 'running'
                or not isinstance(report, dict) or report is not getattr(task, '_first_report', None)
                or report.get('finalized') or not self.map_id or not self.route_id
                or not isinstance(self.run_id, str) or not self.run_id
                or self.run_out != getattr(task, '_first_out', None)
                or fix.run_id != self.run_id or fix.source != 'input_track_sift'
                or fix.map_id != self.map_id or fix.route_id != self.route_id
                or type(fix.frame_seq) is not int or not 0 < fix.frame_seq <= 2**53 - 1):
            return None
        # 读许可，而非调用会发松键或改变调度的 owner.check()。看门狗尚未轮到时也不能显示。
        try:
            focused = owner.allowed()
        except Exception:  # 包括原窗口/进程句柄恰在本次读取中关闭。
            focused = False
        if not focused:
            self.focus_lost = True  # 本次接手不复活；不触碰控制侧错误/租期。
            return None
        expires = min(fix.expires, owner.deadline, owner.valid_until)
        now = time.perf_counter()
        if (not fix.stamp <= now < expires or self is not getattr(task, '_input_track_display', None)
                or self.owner is not owner or owner.error is not None or self.latest is not fix
                or report is not getattr(task, '_first_report', None) or report.get('finalized')
                or self.run_out != getattr(task, '_first_out', None)
                or self.map_id != getattr(task, '_patrol_map_id', None) or self.map_id != report.get('map_id')
                or self.route_id != getattr(task, '_patrol_active_route_id', None)
                or self.route_id != (report.get('current_route') or {}).get('route_id')
                or not task.enabled or task.paused or task.exit_event.is_set()
                or getattr(task, '_paused_total', None) != self.pause_generation
                or getattr(task, '_patrol_interrupted', False)):
            return None
        # WS 与 WebView 在同机；传源帧的绝对到期时间，排队/断线不续期。
        return dict(source='input_track_sift', map_id=self.map_id, route_id=self.route_id,
                    run_id=self.run_id, pose_token=self.pose_token, frame_seq=fix.frame_seq,
                    captured_at=fix.stamp, x=fix.xy[0], y=fix.xy[1], uncertainty_world=fix.sigma,
                    heading=fix.heading if fix.heading is not None and math.isfinite(fix.heading) else None,
                    expires_at_ms=int((self.wall_offset + expires) * 1000))


def project_input_track(task, state):
    display = getattr(task, '_input_track_display', None)
    if display is None:
        return
    pose = display.project(task, state['running'] and not state['paused'] and not state['recording_active'])
    state['input_track_pose'] = pose  # null 也有意义：本路线不可回退到普通预测坐标。
    info = state['info']  # 仅修改快照副本，不扩大任务/发现/恢复权限。
    for key in tuple(info):
        if key.split('(', 1)[0] in ('当前坐标', '当前朝向', '镜头先验', '位置来源', '定位误差'):
            del info[key]
    if pose:
        info.update(当前坐标=f"{pose['x']:.1f}, {pose['y']:.1f}",
                    当前朝向='未确认' if pose['heading'] is None else f"{pose['heading']:.1f}°",
                    位置来源='输入轨 · 同帧小地图实测', 定位误差=f"{pose['uncertainty_world']:.1f} 世界单位")
