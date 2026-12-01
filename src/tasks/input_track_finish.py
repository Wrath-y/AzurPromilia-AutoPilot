"""录制收尾动作：原输入轨只读，末尾短S可提前一次消费，无尾S时补默认短刹车。"""
from dataclasses import dataclass

from src.map.input_timeline import Edge


@dataclass(frozen=True)
class FinishPlan:
    prefix: tuple
    brake_seconds: float
    source_brake: tuple = ()

    @property
    def enabled(self):
        return self.brake_seconds > 0

    @property
    def begin_at(self):
        return max((edge.at for edge in self.prefix), default=0.)

    def report(self):
        return dict(policy='recorded-terminal-brake-v29', enabled=self.enabled,
                    duration=self.brake_seconds, prefix_events=len(self.prefix),
                    source_brake=[dict(at=e.at, kind=e.kind, value=e.value) for e in self.source_brake],
                    reason='reuse_recorded_terminal_s_once' if self.source_brake else 'default_short_s_after_forward')


def finish_plan(plan, policy):
    seconds = getattr(policy, 'terminal_brake_seconds', 0.)
    if (seconds <= 0 or plan.samples[-1]['phase'] != 'air'
            or not any(e.kind == 'down' and e.value == 'W' for e in plan.edges)):
        return FinishPlan(plan.edges, 0.)
    source = ()
    prefix = plan.edges
    last_forward_end = max((e.at for e in plan.edges if e.kind == 'up' and e.value == 'W'), default=plan.duration)
    tail_reverse = any(e.kind == 'down' and e.value == 'S' and e.until >= last_forward_end for e in plan.edges)
    if len(plan.edges) >= 2:
        down, up = plan.edges[-2:]
        if (tail_reverse and down.kind == 'down' and down.value == 'S' and up.kind == 'up' and up.value == 'S'
                and down.at >= last_forward_end and down.until == up.at and .05 <= up.at-down.at <= .3):
            source = (down, up)
            seconds = up.at-down.at
            prefix = plan.edges[:-2]
        elif tail_reverse:
            # 长S、S与转向/升降交织或其后仍有动作，保留原移动且不再追加S。
            return FinishPlan(plan.edges, 0.)
    # 已停止全部源输入后才收尾，原首手势、升降与航中转向完整保留。
    return FinishPlan(tuple(prefix), min(.3, max(.05, seconds)), tuple(source))


def brake_edges(at, seconds):
    return (Edge(at + 0.04, 'down', 'W', until=at + 0.04 + seconds), Edge(at + 0.04 + seconds, 'up', 'W'))
