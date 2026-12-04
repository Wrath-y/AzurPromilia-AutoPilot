"""普通 AA 的双锚小地图证据。只有既有路线升降动作能消费独立的证据时钟。"""
from dataclasses import dataclass
import math

from .aa_rejoin import source_token
from .geometry import crop_minimap
from .localizer import Fix, QUERY_HALF

_LOCAL_REJECTIONS = {'few_query_keypoints', 'few_matches', 'few_inliers', 'votes_outside_window'}


@dataclass(frozen=True)
class LocalTerrainResult:
    raw: Fix
    candidate: Fix | None
    prepared: object
    epoch: tuple
    frame_seq: int
    anchors: tuple
    attempted: bool


@dataclass(frozen=True)
class TerrainProof:
    epoch: tuple
    captured_at: float
    anchors: tuple


def _scope(r):
    if (r.brain.phase != 'cruise' or r.brain._recovery_deadline is not None or not r.act.holding
            or not r.est.heading.holding or r.act.cancelled() or not r.act.input_allowed(r.task)
            or r.task._wasd_context != r._context or r._world_airborne() is None
            or getattr(r.task, '_patrol_recorded_path', False)):
        return None
    return (source_token(r), id(r.localizer), id(r.est), r.est.pos.generation, id(r._anchored_terrain),
            r.act.stats['holds'], r.est.heading.hold_since)


def _job(r, frame, stamp, prior, radius, epoch, seq, matcher, anchors, try_match):
    raw = r._fix_job(frame, stamp, prior, radius)
    candidate = prepared = None
    attempted = False
    if (raw.backend == 'sift' and raw.captured_at == stamp and (raw.accepted or
            try_match and raw.reason in _LOCAL_REJECTIONS)
            and 0 <= r.clock.perf_counter()-stamp < .30):
        roi = crop_minimap(frame, QUERY_HALF)
        if roi is not None:
            if raw.accepted:
                prepared = matcher.prepare(roi.image)
            else:
                attempted = True
                candidate = matcher.match(roi.image, stamp, prior, radius)
    return LocalTerrainResult(raw, candidate, prepared, epoch, seq, anchors, attempted)


class TerrainEvidence:
    def __init__(self):
        self.epoch = self.matcher = self.proof = None
        self.anchors = ()
        self.last_seq = 0
        self.last_stamp = self.last_try = -math.inf
        self.misses = self.tries = 0

    def submit(self, r, frame, stamp, prior, radius, source):
        if (source is None or source[0] != stamp or r.brain.target is None
                or not r.brain.target.has_action or not r.brain._cursor_at <= stamp
                or not 0 <= r.clock.perf_counter()-stamp <= .30):
            return None
        scope = _scope(r)
        if scope is None:
            return None
        epoch = (scope, r.brain.cursor, r.brain._cursor_at)
        if self.epoch != epoch:
            from .anchored_terrain import AnchoredTerrainMatcher
            self.__init__()
            self.epoch = epoch
            self.matcher = AnchoredTerrainMatcher(r.localizer.corridor.scale, r.units, r.speed)
        seq = source[1]
        if seq <= self.last_seq or stamp <= self.last_stamp:
            return None
        try_match = (self.misses >= 1 and len(self.anchors) == 2 and self.tries < 6
                     and stamp-self.last_try >= .40 and 0 < stamp-self.anchors[0] <= 4.)
        submitted = r.pipeline.fix.submit(_job, r, frame, stamp, prior, radius, epoch, seq,
                                          self.matcher, self.anchors, try_match)
        if submitted:
            self.last_seq, self.last_stamp = seq, stamp
            if try_match:
                self.tries += 1
                self.last_try = stamp
        return submitted

    def receive(self, r, item, fused):
        raw = item.raw
        stamp = raw.captured_at
        report = r.auto_report.setdefault('anchored_terrain_evidence', {})
        if (self.epoch != item.epoch or item.epoch != (_scope(r), r.brain.cursor, r.brain._cursor_at)
                or item.frame_seq != self.last_seq or stamp != self.last_stamp
                or not 0 <= r.clock.perf_counter()-stamp <= .40):
            report['last_result'] = 'stale_context'
            return
        fusion = r.est._last_fix_fusion or {}
        if raw.accepted:
            self.misses = 0
            if (fused and raw.backend == 'sift' and fusion.get('fused') and not fusion['reason']
                    and fusion['captured_at'] == stamp and r.est.pos.last_fix_at == stamp
                    and item.prepared is not None):
                self.matcher.remember_prepared(item.prepared, raw)
                anchors = self.matcher.anchor_times
                if anchors != self.anchors:
                    self.anchors = anchors
                    self.tries, self.last_try = 0, -math.inf
            return
        self.misses = self.misses+1 if raw.backend == 'sift' and raw.reason in _LOCAL_REJECTIONS else 0
        if not item.attempted:
            return
        report['attempts'] = report.get('attempts', 0)+1
        report.update(captured_at=stamp, anchor_times=item.anchors, cursor=r.brain.cursor)
        fix = item.candidate
        if (fix is None or not fix.accepted or fix.backend != 'anchored_terrain' or fix.captured_at != stamp
                or item.anchors != self.anchors or len(item.anchors) != 2
                or self.proof and self.proof.captured_at >= stamp):
            report['last_result'] = 'no_new_candidate'
            return
        if not r.est.pos.position_consistent(fix.position, fix.sigma, stamp):
            report['last_result'] = 'innovation_gate'
            return
        self.proof = TerrainProof(item.epoch, stamp, item.anchors)
        report.update(last_result='accepted', position=tuple(fix.position), sigma=fix.sigma,
                      accepted=report.get('accepted', 0)+1, accepted_at=stamp)

    def bind(self, r, offer):
        proof = self.proof
        if (proof is not None and proof.epoch == (_scope(r), offer['cursor'], r.brain._cursor_at)
                and offer['epoch'] == proof.epoch[0][-2] and offer['proof'] <= proof.captured_at
                and 0 <= r.clock.perf_counter()-proof.captured_at < 8.):
            offer['terrain_proof'] = proof

    @staticmethod
    def source_at(r, st):
        if getattr(r, '_anchored_terrain', None) is None:
            return st.last_fix_at
        action = r._vertical or (r._vertical_queue[0] if r._vertical_queue else None)
        proof = action.get('terrain_proof') if action else None
        if (proof is not None and st.last_fix_at is not None and st.last_fix_at < proof.captured_at <= st.t
                and action['cursor'] == proof.epoch[1] and action['proof'] <= proof.captured_at
                and r.brain.cursor in (action['cursor'], action['cursor']+1)
                and _scope(r) == proof.epoch[0]):
            return proof.captured_at
        return st.last_fix_at
