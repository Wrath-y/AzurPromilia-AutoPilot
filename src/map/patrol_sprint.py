"""巡航冲刺（Shift）判定：只在"安全直飞"时用，且冲刺段不计入里程学习。

用户需求（2026-10）：

* 设置里已有开关（``冲刺加速``）与 CD（``冲刺冷却``，默认 8s）；
  游戏内技能每 5.5s 可用，取 6s 冗余更稳。
* **转折点、精确调参时不要冲刺**——冲刺会破坏里程推算的前提。
* 正常直飞（离下一个航点还有一段）时用，缩短航线耗时。

设计取舍（为什么这样"暂停 gain 学习"）：

* 冲刺带来额外位移，若被 ``MotionLearning.observe()`` 当成"速度变快"，
  会把 ``gain`` 学歪，进而污染后续所有盲飞推算。
* 所以冲刺只发生在**两批定位之间**的直飞段，并把这一段标记为
  ``unverified``（不计入学习证据）。这与既有 ``interrupted`` /
  ``camera`` 的排除语义一致，不需要新增学习通道。
* 冲刺后立刻让下一批以**实测定位**重启，误差自然清零。

判定必须同时满足（否则不冲刺）：

1. 配置开关打开，且 CD 已过；
2. 正在直飞（``direction_held == 'W'``），不是在转向/侧移；
3. 当前段已经稳定运行（离起步超过起步斜坡，避免叠加加速）；
4. 离目标航点还有足够余量（接近航点时留给精确进近）；
5. 本段不是 must_reach 的紧半径进近；
6. 定位层级可信（避免在盲飞中冲刺把误差放大）。
"""
from __future__ import annotations

from dataclasses import dataclass

#: 游戏内冲刺技能 5.5s 可用；取 6s 作为冗余默认值。
DEFAULT_SPRINT_COOLDOWN = 6.0
#: 单次冲刺时长上限（秒）。太长会让转弯来不及。
MAX_SPRINT_SECONDS = 1.5
#: 离目标小于该米数就不冲刺——留给精确进近。
SPRINT_MIN_REMAINING_METERS = 45.0
#: 起步斜坡内不冲刺（等巡航速度稳定）。
SPRINT_MIN_HELD_SECONDS = 1.2


@dataclass(frozen=True)
class SprintDecision:
    allowed: bool
    reason: str


def should_sprint(*, enabled: bool, now: float, last_sprint_at: float,
                  cooldown: float, direction_held: str | None,
                  remaining_meters: float, must_reach: bool,
                  held_seconds: float, trusted: bool,
                  turning: bool) -> SprintDecision:
    """纯判定函数：满足全部安全条件才允许冲刺。

    保持无副作用、不读全局状态，便于离线回归。
    """
    if not enabled:
        return SprintDecision(False, "sprint disabled in settings")
    if direction_held != "W":
        return SprintDecision(False, f"not flying straight (held={direction_held!r})")
    if turning:
        return SprintDecision(False, "turning or camera correction in progress")
    if not trusted:
        return SprintDecision(False, "localization not trusted; sprint would amplify drift")
    if must_reach:
        return SprintDecision(False, "must-reach waypoint approach; keep precise")
    if remaining_meters < SPRINT_MIN_REMAINING_METERS:
        return SprintDecision(
            False, f"only {remaining_meters:.0f}m to waypoint; reserve for precise approach")
    if held_seconds < SPRINT_MIN_HELD_SECONDS:
        return SprintDecision(
            False, f"segment too young ({held_seconds:.2f}s); let cruise speed settle")
    elapsed = now - last_sprint_at
    if elapsed < cooldown:
        return SprintDecision(False, f"cooldown {elapsed:.1f}/{cooldown:.1f}s")
    return SprintDecision(True, "straight cruise with margin; sprint")
