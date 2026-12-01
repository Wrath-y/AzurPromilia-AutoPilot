"""录制回放默认容错政策；普通航点控制不读取，严格版仅供历史对照与回退。"""
from dataclasses import asdict, dataclass, replace


FOLLOW_WORLD_LEASE_SECONDS = .65  # 同一证据的有效期，只由原截图时刻起算。


@dataclass(frozen=True)
class PlaybackPolicy:
    version: str
    tolerant: bool = False
    soft_lateness: float = .045
    mouse_lateness: float = .045
    key_lateness: float = .045
    release_lateness: float = .045
    max_late_mouse_packets: int = 0
    max_late_mouse_motion: int = 0
    max_drain_seconds: float = 0.
    separate_turn_receipt: bool = False
    turn_release_handoff: float = 0.
    same_time_turn_batch: int = 0
    release_drain_seconds: float = 0.
    release_drain_packets: int = 0
    release_drain_max_packet: int = 0
    release_drain_motion: int = 0
    release_drain_source_span: float = 0.
    coherent_turn_packets: int = 0
    coherent_turn_motion: int = 0
    coherent_turn_span: float = 0.
    dense_turn_motion: int = 0
    dense_turn_max_packet: int = 0
    dense_turn_span: float = 0.
    vertical_down_fraction: float = .1
    horizontal_down_fraction: float = .5
    position_age: float = .45
    world_age: float = .45
    pose_soft_meters: float = 8.
    pose_hard_meters: float = 8.
    pose_confirm_seconds: float = 0.
    pose_reject_span: float = .25
    phase_confirm_seconds: float = 0.
    origin_meters: float = 6.
    endpoint_meters: float = 6.
    endpoint_seconds: float = 0.
    terminal_observe_grace: float = 0.
    terminal_brake_seconds: float = 0.

    def to_dict(self):
        return asdict(self)


STRICT = PlaybackPolicy('recorded-strict-v27')
RECORDED_V31 = PlaybackPolicy('recorded-coherent-drain-v31', tolerant=True,
    mouse_lateness=.15, key_lateness=.08, release_lateness=.10,
    max_late_mouse_packets=24, max_late_mouse_motion=48, max_drain_seconds=.025,
    coherent_turn_packets=8, coherent_turn_motion=120, coherent_turn_span=.055,
    position_age=.8, world_age=.8, pose_soft_meters=8., pose_hard_meters=20.,
    pose_confirm_seconds=.8, phase_confirm_seconds=.8,
    origin_meters=8., endpoint_meters=10., endpoint_seconds=1.2, terminal_brake_seconds=.12)

# 两层积压仍共用 24 包总上限和单次 25ms 提交窗口，不续键位或相位期限。
RECORDED_V32 = replace(RECORDED_V31, version='recorded-layered-drain-v32',
    dense_turn_max_packet=12, dense_turn_motion=72, dense_turn_span=.10)

RECORDED_V33 = replace(RECORDED_V32, version='recorded-separated-receipt-v33',
    separate_turn_receipt=True, max_drain_seconds=.075,
    coherent_turn_packets=16, coherent_turn_motion=224, coherent_turn_span=.12,
    dense_turn_motion=88, dense_turn_span=.12,
    position_age=.95, world_age=.95, pose_confirm_seconds=.95, pose_reject_span=.35,
    phase_confirm_seconds=.95, terminal_observe_grace=.35)

RECORDED_V34 = replace(RECORDED_V33, version='recorded-release-handoff-v34',
    turn_release_handoff=.010, same_time_turn_batch=24)

RECORDED_DEFAULT = replace(RECORDED_V34, version='recorded-bounded-late-drain-v35',
    max_drain_seconds=.110, mouse_lateness=.200,
    release_drain_seconds=.035, release_drain_packets=12, release_drain_max_packet=12,
    release_drain_motion=48, release_drain_source_span=.030,
    position_age=1.20, world_age=1.20, pose_confirm_seconds=1.20, phase_confirm_seconds=1.20)
