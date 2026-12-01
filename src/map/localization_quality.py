"""Localization evidence policy, independent of capture/input and matching code.

A navigation tier describes relative tracking usability, NOT absolute accuracy.
The existing 45m coarse allowance is retained for uncalibrated minimap matches
(including high scores); it is a conservative policy value, not a measured error
bound. Live absolute-error / false-acceptance calibration remains required.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LocalizationQuality:
    navigation_tier: str
    uncertainty_units: float
    source: str
    method: str
    match_score: float | None
    captured_at: float | None
    uncertainty_basis: str = "uncalibrated_conservative_allowance"
    uncertainty_is_conservative: bool = True
    absolute_verified: bool = False
    absolute_evidence_id: str | None = None

    def coordinate_anchor_eligible(self, *, frame_stamp, now, units_per_meter):
        """The 45m icon gate additionally requires a <=10m measured player pose.

        Callers may provide independently validated same-frame big-map evidence
        or documented minimap calibration, with its original evidence ID. Score,
        temporal stability and an old navigation prior cannot supply that proof.
        This is only the player-pose gate; icon radius/edge gates remain separate.
        """
        try:
            stamp, current, units, error = map(float,
                (frame_stamp, now, units_per_meter, self.uncertainty_units))
        except (TypeError, ValueError, OverflowError):
            return False
        return bool(
            self.absolute_verified and self.absolute_evidence_id
            and not self.uncertainty_is_conservative
            and self.uncertainty_basis in {"independent_same_frame_bigmap", "measured_minimap_calibration"}
            and self.captured_at == stamp
            and all(math.isfinite(v) for v in (stamp, current, units, error))
            and units > 0 and 0 < error <= 10. * units
            and 0 <= current - stamp <= .75)

    def to_dict(self):
        # asdict 保留 NumPy 标量；报告只输出既定字段，未知数值统一为 null。
        def number(value):
            if value is None:
                return None
            value = float(value)
            return value if math.isfinite(value) else None

        return dict(navigation_tier=self.navigation_tier,
            uncertainty_units=number(self.uncertainty_units), source=self.source,
            method=self.method, match_score=number(self.match_score),
            captured_at=number(self.captured_at), uncertainty_basis=self.uncertainty_basis,
            uncertainty_is_conservative=bool(self.uncertainty_is_conservative),
            absolute_verified=bool(self.absolute_verified),
            absolute_evidence_id=self.absolute_evidence_id)


def minimap_localization_quality(*, score, trusted_score, watch_score,
                                 units_per_meter, method, captured_at=None,
                                 source="minimap_terrain"):
    """Preserve matcher score tiers without inventing absolute calibration.

    Landmarks retain their original method/source and watch-only navigation
    semantics. No number of stable samples upgrades this evidence or its error.
    """
    score, trusted, watch, units = map(float,
        (score, trusted_score, watch_score, units_per_meter))
    if not all(math.isfinite(v) for v in (score, trusted, watch, units)) or units <= 0:
        raise ValueError("定位分数和世界比例必须是有限数值，比例必须为正")
    if captured_at is not None:
        captured_at = float(captured_at)
        if not math.isfinite(captured_at):
            raise ValueError("定位截图时间戳必须是有限数值")
    tier = ("watch" if source == "minimap_landmark" else
            "trusted" if score >= trusted else "watch" if score >= watch else "unavailable")
    return LocalizationQuality(navigation_tier=tier, uncertainty_units=45. * units,
        source=source, method=str(method), match_score=score, captured_at=captured_at)


def sift_localization_quality(fix):
    """保留 SIFT 原生接受结论；sigma 只供相对导航，不等于绝对误差标定。

    消费者以 source/method 区分 NCC；三倍原生 sigma 作为导航余量，
    不读取用户 NCC 分数阈值，也不把内点数映射为虚构的相关分数。
    """
    stamp, sigma = float(fix.captured_at), float(fix.sigma)
    if (not fix.accepted or fix.backend != 'sift' or fix.position is None
            or not all(math.isfinite(v) for v in (*fix.position, stamp, sigma))
            or sigma <= 0):
        raise ValueError('SIFT 定位必须有原生接受结论、有限位置和正 sigma')
    return LocalizationQuality(navigation_tier='trusted', uncertainty_units=3. * sigma,
        source='minimap_sift', method='sift_translation_vote', match_score=None,
        captured_at=stamp, uncertainty_basis='native_sift_sigma_3x_uncalibrated',
        uncertainty_is_conservative=True, absolute_verified=False)
