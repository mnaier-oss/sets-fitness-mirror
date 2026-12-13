"""动作识别器的统一接口，以及所有动作共用的一套东西：单臂状态机、滞回、连续确认、计数锁。

状态机接收的不是原始关键点，而是第二层算好的运动特征（FeatureFrame）。以后换姿态模型，这里不用动。

单臂的状态流转：
    BOTTOM → RISING → TOP → LOWERING → COMPLETED →（等协调器给结论）→ BOTTOM

保护机制：
- 滞回：进入一个状态和离开它用不同的阈值（in_xxx 与 left_xxx）
- 连续确认：任何切换条件都要连续满足一段时间，单帧异常切不了状态；帧来得慢时（两帧间隔已经不短于
  要确认的时长）第一帧就算确认，否则帧率一低，真动作会被等没
- 计数锁：一次周期结束、回到 BOTTOM 并稳住之后，才允许开始下一次；刚被确认在底部的不用再等
- 丢点容错：短时间内关键点丢失就原地等待，超过容错时间放弃本次周期。已经到顶之后手臂看不见
  （人还在画面里，只是手放出了画面）不算丢，按做完算
- 时间约束：抬举、下降、整个周期都有最短和最长时长
所有时长都按真实时间戳算。
"""
from __future__ import annotations

import math
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

from exercise_features import ArmFeatures, FeatureFrame


class ArmState(str, Enum):
    BOTTOM = "BOTTOM"
    RISING = "RISING"  # 正在抬起 / 上推。对外显示的名字由各动作自己定（LIFTING、PRESSING）
    TOP = "TOP"
    LOWERING = "LOWERING"
    COMPLETED = "COMPLETED"  # 本臂的周期已完成，等协调器确认


# 单臂自己放弃一次周期的原因（协调器据此说明是哪一臂、因为什么没计数）
ARM_FAILURES = ("ABORTED_BEFORE_TOP", "TOO_FAST", "TOO_SLOW", "KEYPOINT_LOST")


@dataclass
class CycleRecord:
    """一次动作周期的三个时刻（真实时间戳，秒）和顶峰度量值。"""

    start_ts: float
    top_ts: float | None = None
    end_ts: float | None = None
    peak: float = -math.inf


@dataclass
class ArmSnapshot:
    side: str
    state: ArmState
    display_state: str
    cycle: CycleRecord | None
    reason: str  # 最近一次状态变化的原因，调试用


class ExerciseRules(ABC):
    """每个动作只需要回答这几个问题。带 left_ 的是「离开」条件，和「进入」条件用不同阈值，形成滞回。"""

    rising_name: ClassVar[str] = "RISING"

    @abstractmethod
    def in_bottom(self, arm: ArmFeatures, frame: FeatureFrame) -> bool: ...

    @abstractmethod
    def left_bottom(self, arm: ArmFeatures, frame: FeatureFrame) -> bool: ...

    @abstractmethod
    def is_rising(self, arm: ArmFeatures, frame: FeatureFrame) -> bool: ...

    @abstractmethod
    def in_top(self, arm: ArmFeatures, frame: FeatureFrame) -> bool: ...

    @abstractmethod
    def left_top(self, arm: ArmFeatures, frame: FeatureFrame) -> bool: ...

    @abstractmethod
    def measure(self, arm: ArmFeatures) -> float: ...


class ArmCycleMachine:
    """单臂的动作周期状态机。左右臂各一个，互不覆盖。"""

    def __init__(self, side: str, rules: ExerciseRules, timing) -> None:
        self.side = side
        self._rules = rules
        self._timing = timing
        self.state = ArmState.BOTTOM
        self.cycle: CycleRecord | None = None
        self.reason = "INIT"
        self._bottom_confirmed = False  # 计数锁：在底部稳住过才算
        self._holds: dict[str, float] = {}
        self._last_valid_ts: float | None = None
        self._gap = 0.0  # 距上一个有效特征过了多久
        self._pose_lost = False  # 这段丢点期间人是不是离开过画面

    def snapshot(self) -> ArmSnapshot:
        display = self._rules.rising_name if self.state is ArmState.RISING else self.state.value
        return ArmSnapshot(self.side, self.state, display, self.cycle, self.reason)

    def update(self, timestamp: float, arm: ArmFeatures | None, frame: FeatureFrame | None) -> ArmSnapshot:
        self._gap = 0.0 if self._last_valid_ts is None else timestamp - self._last_valid_ts
        lost_too_long = self._gap > self._timing.keypoint_loss_tolerance
        # 到顶之后人还在画面里、只是这条手臂看不到了（手放出画面）：不算丢
        arm_vanished = self.state in (ArmState.TOP, ArmState.LOWERING) and frame is not None and frame.pose_valid
        if arm is None or not arm.valid:
            self._pose_lost = self._pose_lost or (frame is not None and not frame.pose_valid)
            # 丢点：容错时间内原地等待（条件计时不前进也不清零），超时就放弃本次周期
            if lost_too_long and self.cycle is not None and self.state is not ArmState.COMPLETED:
                if arm_vanished:
                    self.cycle.end_ts = timestamp  # 到顶以后手放出画面了：这次按做完算
                    self._finish()
                else:
                    self._to_bottom("KEYPOINT_LOST")
            return self.snapshot()
        if lost_too_long:
            if self.state is ArmState.BOTTOM and self._pose_lost:
                self._to_bottom("KEYPOINT_LOST")  # 人离开过画面：回来重新确认底部
            elif self.state not in (ArmState.BOTTOM, ArmState.COMPLETED):
                # 隔了太久才回来，不接着之前的周期。已经做完的在等协调器结论，不动它
                if arm_vanished:
                    self._resume_after_loss(timestamp, arm, frame)
                else:
                    self._to_bottom("KEYPOINT_LOST")
        self._pose_lost = False
        self._last_valid_ts = timestamp
        self._step(timestamp, arm, frame)
        if self.cycle is not None:
            self.cycle.peak = max(self.cycle.peak, self._rules.measure(arm))
        return self.snapshot()

    def abort(self, reason: str) -> None:
        """协调器判定本次周期作废：丢掉周期，回到底部重新确认。"""
        if self.state is not ArmState.BOTTOM:
            self._to_bottom(reason)

    def release(self, reason: str) -> None:
        """协调器已对本次周期给出结论（计数或作废）：解锁，允许下一次。手臂刚做完，就在底部，不用再确认。"""
        if self.state is ArmState.COMPLETED:
            self._to_bottom(reason, at_bottom=True)

    def reset(self) -> None:
        self._to_bottom("RESET")

    # ---- 内部 ----

    def _held(self, key: str, condition: bool, t: float, duration: float, first_frame_counts: bool = True) -> float | None:
        """条件连续满足 duration 秒才算数，返回条件首次成立的时刻；中途断掉就重新计时。

        距上一个有效特征已经不短于 duration 时，第一个满足的帧就算数（first_frame_counts）：
        两帧之间隔了这么久，再等下一帧去确认，只会把真动作等没。
        """
        if not condition:
            self._holds.pop(key, None)
            return None
        since = self._holds.get(key)
        if since is None:
            self._holds[key] = t
            return t if first_frame_counts and self._gap >= duration else None
        return since if t - since >= duration else None

    def _step(self, t: float, arm: ArmFeatures, frame: FeatureFrame | None) -> None:
        r, T = self._rules, self._timing
        if self.state is ArmState.BOTTOM:
            if not self._bottom_confirmed:
                if self._held("bottom", r.in_bottom(arm, frame), t, T.bottom_confirm_time) is not None:
                    self._bottom_confirmed = True
                    self.reason = "BOTTOM_CONFIRMED"
                    self._holds.clear()
                return
            since = self._held("start", r.left_bottom(arm, frame) and r.is_rising(arm, frame), t, T.confirm_time)
            if since is not None:
                self._enter(ArmState.RISING, "STARTED")
                self.cycle = CycleRecord(start_ts=since, peak=r.measure(arm))
            return

        cycle = self.cycle
        if t - cycle.start_ts > T.max_rep_duration:
            self._to_bottom("TOO_SLOW")
            return
        if self.state is ArmState.RISING:
            since = self._held("top", r.in_top(arm, frame), t, T.top_hold_duration)
            if since is not None:
                cycle.top_ts = since
                self._enter(ArmState.TOP, "TOP_REACHED")
            elif self._held("abort", r.in_bottom(arm, frame), t, T.confirm_time, first_frame_counts=False) is not None:
                # 抬到一半在底部附近抖一帧不该作废，所以这一条总是要连续两帧
                self._to_bottom("ABORTED_BEFORE_TOP", at_bottom=True)
        elif self.state is ArmState.TOP:
            if self._held("lower", r.left_top(arm, frame), t, T.confirm_time) is not None:
                self._enter(ArmState.LOWERING, "LOWERING_STARTED")
        elif self.state is ArmState.LOWERING:
            done_since = self._held("done", r.in_bottom(arm, frame), t, T.confirm_time)
            if done_since is not None:
                cycle.end_ts = done_since
                self._finish(at_bottom=True)
            else:
                top_since = self._held("top", r.in_top(arm, frame), t, T.top_hold_duration)
                if top_since is not None:  # 降到一半又抬回顶峰：还是同一个周期，不重新计时
                    cycle.top_ts = top_since
                    self._enter(ArmState.TOP, "TOP_REACHED_AGAIN")

    def _resume_after_loss(self, t: float, arm: ArmFeatures, frame: FeatureFrame) -> None:
        """到顶之后隔了很久才重新看到这条手臂。还停在顶上、或者已经回到底部：照常走完剩下的。
        停在中间高度：这一段没看见，只可能是放下去之后又抬起来了，上一次按做完算。"""
        if self._rules.in_top(arm, frame) or self._rules.in_bottom(arm, frame):
            return
        self.cycle.end_ts = t
        self._finish()

    def _finish(self, at_bottom: bool = False) -> None:
        cycle, T = self.cycle, self._timing
        lift = cycle.top_ts - cycle.start_ts
        lower = cycle.end_ts - cycle.top_ts
        total = cycle.end_ts - cycle.start_ts
        if lift < T.min_phase_duration or lower < T.min_phase_duration or total < T.min_rep_duration:
            self._to_bottom("TOO_FAST", at_bottom=at_bottom)
            return
        self._enter(ArmState.COMPLETED, "CYCLE_COMPLETE")

    def _enter(self, state: ArmState, reason: str) -> None:
        self.state = state
        self.reason = reason
        self._holds.clear()

    def _to_bottom(self, reason: str, at_bottom: bool = False) -> None:
        """回到底部。at_bottom：这条手臂刚被确认就在底部（做完了、或是从底部附近回落的），
        计数锁保持已确认，下一次抬起不用再等「看见底部」。"""
        self.state = ArmState.BOTTOM
        self.cycle = None
        self._bottom_confirmed = at_bottom
        self.reason = reason
        self._holds.clear()


@dataclass(frozen=True)
class RepEvent:
    """一次有效的完整动作。event_id 全局唯一，前端按它去重；计数以后端为准。"""

    event_id: str
    exercise: str
    rep_count: int
    timestamp: float  # Unix 时间
    start_ts: float  # 下面三个是单调时钟
    top_ts: float
    end_ts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "rep_completed",
            "event_id": self.event_id,
            "exercise": self.exercise,
            "rep_count": self.rep_count,
            "timestamp": self.timestamp,
            "duration": round(self.end_ts - self.start_ts, 3),
        }


@dataclass
class RecognizerOutput:
    exercise: str
    left_state: str
    right_state: str
    bilateral_state: str
    rep_count: int
    reason: str
    left_reason: str
    right_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exercise": self.exercise,
            "left_state": self.left_state,
            "right_state": self.right_state,
            "bilateral_state": self.bilateral_state,
            "rep_count": self.rep_count,
            "reason": self.reason,
            "left_reason": self.left_reason,
            "right_reason": self.right_reason,
        }


class ExerciseRecognizer(ABC):
    """一个动作的识别器：左右臂各一台状态机 + 一个双侧协调器。"""

    name: ClassVar[str] = ""

    def __init__(self, config) -> None:
        from bilateral_coordinator import BilateralCoordinator  # 在这里导入，避免和 base 互相导入

        self._config = config
        self.rep_count = 0
        self._left = ArmCycleMachine("left", self.make_rules("left"), config.timing)
        self._right = ArmCycleMachine("right", self.make_rules("right"), config.timing)
        self._coordinator = BilateralCoordinator(config.timing.bilateral_sync_window, config.timing.single_arm_counts)

    @abstractmethod
    def make_rules(self, side: str) -> ExerciseRules: ...

    def reset(self) -> None:
        self.rep_count = 0
        self._left.reset()
        self._right.reset()
        self._coordinator.reset()

    def restart_cycles(self, reason: str = "RESTART") -> None:
        """保留计数，但放弃正在进行中的周期（暂停后恢复时用）。"""
        self._left.abort(reason)
        self._right.abort(reason)
        self._coordinator.reset()

    def update(self, frame: FeatureFrame) -> list[RepEvent]:
        left = self._left.update(frame.timestamp, frame.left, frame)
        right = self._right.update(frame.timestamp, frame.right, frame)
        decision = self._coordinator.update(frame.timestamp, left, right)
        for side in decision.release:
            getattr(self, f"_{side}").release(decision.reason)
        for side in decision.abort:
            getattr(self, f"_{side}").abort(decision.reason)
        if not decision.counted:
            return []
        self.rep_count += 1
        return [RepEvent(uuid.uuid4().hex, self.name, self.rep_count, time.time(),
                         decision.start_ts, decision.top_ts, decision.end_ts)]

    def output(self) -> RecognizerOutput:
        return RecognizerOutput(
            self.name, self._left.snapshot().display_state, self._right.snapshot().display_state,
            self._coordinator.state.value, self.rep_count, self._coordinator.reason,
            self._left.reason, self._right.reason,
        )
