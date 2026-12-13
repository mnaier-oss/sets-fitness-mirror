"""双侧协调器：左右臂各自跑完一个周期之后，由它判断这一回算不算一次有效的双侧动作。

默认是双侧同步模式：两臂都完成完整周期，而且开始、到顶、结束的时刻相差都在同步窗口之内，才计数。
一臂先完成时先等着；等过了窗口另一臂还没完成，这次就作废。两臂的状态互不覆盖。

每一次作废都带原因（哪一臂、因为什么），回答「为什么这一次没计数」。
单侧训练模式留了接口，第一期不实现。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from exercises.base import ARM_FAILURES, ArmSnapshot, ArmState

SIDES = ("left", "right")
ACTIVE = (ArmState.RISING, ArmState.TOP, ArmState.LOWERING)


class BilateralState(str, Enum):
    IDLE = "IDLE"
    WAITING_FOR_TOP = "WAITING_FOR_TOP"  # 至少一臂已开始，等两臂都到顶
    WAITING_FOR_COMPLETION = "WAITING_FOR_COMPLETION"  # 两臂都到过顶，等两臂都回到底部
    WAITING_RESET = "WAITING_RESET"  # 本次作废，等两臂都实际回到底部


@dataclass(frozen=True)
class CoordinationDecision:
    counted: bool = False
    release: tuple[str, ...] = ()  # 已完成、可以解锁的臂
    abort: tuple[str, ...] = ()  # 还在周期中、需要作废的臂
    reason: str = ""
    start_ts: float = 0.0  # 计数时两臂的平均时刻
    top_ts: float = 0.0
    end_ts: float = 0.0


class BilateralCoordinator:
    def __init__(self, sync_window: float, single_arm_counts: bool = False) -> None:
        self._window = sync_window
        self._single_counts = single_arm_counts  # 容错：一臂完整做完一次就算一次，另一臂没跟上不作废
        self.state = BilateralState.IDLE
        self.reason = ""  # 最近一次结论：COUNTED，或者作废的原因
        self._first_ts = 0.0

    def reset(self) -> None:
        self.state = BilateralState.IDLE
        self.reason = ""
        self._first_ts = 0.0

    def update(self, t: float, left: ArmSnapshot, right: ArmSnapshot) -> CoordinationDecision:
        snaps = {"left": left, "right": right}
        if self.state is BilateralState.WAITING_RESET:
            if left.state is ArmState.BOTTOM and right.state is ArmState.BOTTOM:
                self._set(BilateralState.IDLE)
            return CoordinationDecision()

        active = [side for side in SIDES if snaps[side].state in ACTIVE or snaps[side].state is ArmState.COMPLETED]
        if self.state is BilateralState.IDLE:
            if not active:
                return CoordinationDecision()
            self._first_ts = min(snaps[side].cycle.start_ts for side in active)
            self._set(BilateralState.WAITING_FOR_TOP, "")  # 新的一轮开始，上一轮的结论不再显示
        if not active:
            # 两臂都已自行放弃（太快、太慢、没到顶就回落、丢点）：没有正在进行的东西，立刻回到空闲，
            # 不让下一轮因为还在等同步窗口而被误判
            self._set(BilateralState.IDLE)
            return CoordinationDecision()

        if len(active) < 2:
            missing = next(side for side in SIDES if side not in active)
            if t - self._first_ts > self._window:
                if self._single_counts:  # 容错：做完了就算，还在做就先等着（它自己放弃了就回到空闲），不再作废
                    done = snaps[active[0]]
                    if done.state is ArmState.COMPLETED:
                        return self._count_one(done.cycle, snaps[missing])  # 另一臂压根没跟上：做完的这一臂算一次
                    return CoordinationDecision()
                return self._reject(self._dropout_reason(snaps[missing]), snaps)
            return CoordinationDecision()

        left_cycle, right_cycle = left.cycle, right.cycle
        # 严格模式才查起、顶、落三处同步；容错模式只看有没有一臂完整做完
        if not self._single_counts and abs(left_cycle.start_ts - right_cycle.start_ts) > self._window:
            return self._reject("START_SYNC_EXCEEDED", snaps)
        if left_cycle.top_ts is not None and right_cycle.top_ts is not None:
            if not self._single_counts and abs(left_cycle.top_ts - right_cycle.top_ts) > self._window:
                return self._reject("TOP_SYNC_EXCEEDED", snaps)
            if self.state is BilateralState.WAITING_FOR_TOP:
                self._set(BilateralState.WAITING_FOR_COMPLETION)

        if left.state is ArmState.COMPLETED and right.state is ArmState.COMPLETED:
            if not self._single_counts and abs(left_cycle.end_ts - right_cycle.end_ts) > self._window:
                return self._reject("END_SYNC_EXCEEDED", snaps)
            self._set(BilateralState.IDLE, "COUNTED")
            return CoordinationDecision(
                counted=True, release=SIDES, reason="COUNTED",
                start_ts=(left_cycle.start_ts + right_cycle.start_ts) / 2,
                top_ts=(left_cycle.top_ts + right_cycle.top_ts) / 2,
                end_ts=(left_cycle.end_ts + right_cycle.end_ts) / 2,
            )
        if left.state is ArmState.COMPLETED or right.state is ArmState.COMPLETED:
            done = left_cycle if left.state is ArmState.COMPLETED else right_cycle
            other = "RIGHT" if left.state is ArmState.COMPLETED else "LEFT"
            if t - done.end_ts > self._window:
                if self._single_counts:
                    return self._count_one(done, snaps[other.lower()])  # 另一臂还在磨蹭：做完的这一臂算一次，它重来
                return self._reject(f"{other}_ARM_INCOMPLETE", snaps)
        return CoordinationDecision()

    def _count_one(self, cycle, other: ArmSnapshot) -> CoordinationDecision:
        """容错计数：一臂完整做完就算一次。做完的那一臂放开，另一臂没做完就作废重来（免得它稍后做完再记一次）。"""
        self._set(BilateralState.IDLE, "COUNTED")
        return CoordinationDecision(
            counted=True, release=tuple(side for side in SIDES if side != other.side),
            abort=(other.side,) if other.state in ACTIVE else (), reason="COUNTED",
            start_ts=cycle.start_ts, top_ts=cycle.top_ts, end_ts=cycle.end_ts,
        )

    @staticmethod
    def _dropout_reason(snapshot: ArmSnapshot) -> str:
        """不在周期里的那一臂是怎么回事：自己放弃了（带上原因），还是压根没开始。"""
        if snapshot.reason in ARM_FAILURES:
            return f"{snapshot.side.upper()}_{snapshot.reason}"  # 例如 LEFT_TOO_SLOW
        return f"{snapshot.side.upper()}_ARM_NOT_STARTED"

    def _reject(self, reason: str, snaps: dict[str, ArmSnapshot]) -> CoordinationDecision:
        self._set(BilateralState.WAITING_RESET, reason)
        return CoordinationDecision(
            release=tuple(side for side in SIDES if snaps[side].state is ArmState.COMPLETED),
            abort=tuple(side for side in SIDES if snaps[side].state in ACTIVE),
            reason=reason,
        )

    def _set(self, state: BilateralState, reason: str | None = None) -> None:
        self.state = state
        if reason is not None:
            self.reason = reason


class UnilateralCoordinator:
    """预留给单侧训练模式。第一期只做双侧同步计数。"""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("第一期只实现双侧同步计数，单侧模式还没有做")
