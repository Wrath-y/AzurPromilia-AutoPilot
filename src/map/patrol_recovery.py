"""Process-local recovery facts. Reports and old summaries cannot authorize a retry."""
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
import json
from uuid import uuid4

from src.map.daily_patrol import map_identity
from src.map.wasd_navigation import NavigationError

POLICY_KEY = '航线失败处理'
LEGACY_KEY = '航线失败时自动跳至下一航线'


class Policy(StrEnum):
    REJOIN = 'rejoin'
    TELEPORT = 'teleport'
    DEFER = 'defer'


POLICY_LABELS = {
    Policy.REJOIN: '尝试从失败点前一段接回',
    Policy.TELEPORT: '从起点传送重跑失败航线',
    Policy.DEFER: '先执行后续航线，批次结束后手动处理',
}


def policy_for(config):
    value = config.get(POLICY_KEY, '')
    if value == '':  # 旧配置无此字段；只承接显式允许跳过的布尔值。
        return Policy.DEFER if config.get(LEGACY_KEY) is True else Policy.TELEPORT
    return Policy(value)


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


def route_fingerprint(route):
    return _digest(route.to_dict())


def map_fingerprint(world, units):
    def file_identity(path):
        if path is None:
            return None
        stat = path.stat()
        return str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    return _digest(dict(map_id=map_identity(world), map_source=file_identity(world.source_path),
        image=file_identity(world.base_image_path), units=float(units), boundary=world.boundary,
        holes=world.holes, world_size=world.world_size, minimap=asdict(world.minimap),
        teleports=world.teleports, bosses=world.bosses))


class FailureCode(StrEnum):
    RECONFIRM_TIMEOUT = 'reconfirm_timeout'


class RouteExecutionFailure(NavigationError):
    """A route-local evidence failure, not an input/cancellation error."""

    def __init__(self, message, *, code, cursor, confirmed, pulses, report):
        super().__init__(message)
        self.code = code
        self.cursor = cursor
        self.confirmed = confirmed
        self.pulses = pulses
        # Only used after runner shutdown, when the final cleanup receipts are available.
        self.report = report

    def cleanup_confirmed(self):
        return (self.report.get('pipeline_stopped') is True
                and self.report.get('world_range_stopped', True) is True
                and not any(self.report.get(key) for key in (
                    'exit_interruption', 'exit_release_error', 'exit_drain_error', 'exit_brake_error',
                    'exit_publish_error', 'aa_cleanup_error', 'aa_io_timeout', 'recorder_error')))


class ActionState(StrEnum):
    NOT_SENT = 'not_sent'
    DISPATCHED_OR_UNKNOWN = 'dispatched_or_unknown'
    COMPLETED = 'completed'


def altitude_ledger(route, records):
    states = {i: ActionState.NOT_SENT for i, point in enumerate(route.waypoints) if point.altitude_seconds}
    for row in records:
        index = row.get('waypoint_index')
        if index not in states or row.get('waypoint_id') != route.waypoints[index].waypoint_id:
            continue
        status = row.get('status')
        if status == 'completed':
            states[index] = ActionState.COMPLETED
        elif status != 'fallback' and states[index] != ActionState.COMPLETED:
            # Missing/partial receipts cannot grant permission to replay an action.
            states[index] = ActionState.DISPATCHED_OR_UNKNOWN
    return tuple(states.items())


def independent_action_ledger(route, records):
    states = {a.action_id: ActionState.NOT_SENT for point in route.waypoints for a in point.actions}
    for row in records:
        identity = row.get('action_id')
        if identity not in states:
            continue
        if row.get('status') == 'completed':
            states[identity] = ActionState.COMPLETED
        elif row.get('status') not in ('not_dispatched', 'fallback') and states[identity] != ActionState.COMPLETED:
            states[identity] = ActionState.DISPATCHED_OR_UNKNOWN
    return tuple(states.items())


@dataclass(frozen=True)
class Candidate:
    token: str
    batch_id: str
    attempt_id: str
    map_id: str
    map_digest: str
    route_id: str
    route_digest: str
    cursor: int
    confirmed: tuple[str, ...]
    actions: tuple[tuple[int, ActionState], ...]
    code: FailureCode
    independent_actions: tuple[tuple[str, ActionState], ...] = ()

    @classmethod
    def create(cls, *, batch_id, attempt_id, world, units, route, failure, records):
        return cls(uuid4().hex, batch_id, attempt_id, map_identity(world), map_fingerprint(world, units),
                   route.route_id, route_fingerprint(route), failure.cursor, failure.confirmed,
                   altitude_ledger(route, records), failure.code, independent_action_ledger(route, records))

    @property
    def suppress_actions(self):
        return frozenset(identity for identity, state in self.independent_actions if state != ActionState.NOT_SENT)

    @property
    def suppress_altitude(self):
        return frozenset(i for i, state in self.actions if state != ActionState.NOT_SENT)

    def validate(self, world, units, route):
        if (world is None or map_identity(world) != self.map_id or map_fingerprint(world, units) != self.map_digest):
            raise NavigationError('上次失败航线的地图或定位配置已变化，不能恢复')
        if route is None or route.route_id != self.route_id or route_fingerprint(route) != self.route_digest:
            raise NavigationError('上次失败航线已编辑或删除，不能恢复')
        return route

    def authorization(self, policy):
        return _digest([self.token, policy.value])

    def view(self, policy, pending):
        return dict(token=self.authorization(policy), map_id=self.map_id, route_id=self.route_id, waypoint=self.cursor+1,
                    pending=pending, policy=policy.value, label=POLICY_LABELS[policy],
                    execution='teleport', skipped_altitudes=len(self.suppress_altitude))


@dataclass(frozen=True)
class RecoveryLaunch:
    candidate: Candidate
    policy: Policy
    remaining: tuple[Candidate, ...]
