"""录制跟飞适配共享停车接回；保留原 Owner 的松键回执和绝对截止。"""
from src.autopilot.stopped_rejoin import RejoinResult, rejoin_route as _rejoin_route
from src.tasks.input_track_replay import Owner


def rejoin_route(plan, progress, old_owner, observer, base, latest, *, phase, next_action,
                 cutoff, units, record, clock, wait, watch, max_cross_track_m=15.):
    return _rejoin_route(plan, progress, old_owner, observer, base, latest, phase=phase,
        next_action=next_action, cutoff=cutoff, units=units, record=record, clock=clock,
        wait=wait, watch=watch, owner_factory=Owner, max_cross_track_m=max_cross_track_m)
