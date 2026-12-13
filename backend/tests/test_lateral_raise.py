"""哑铃侧平举识别器的合成数据场景测试。

覆盖交接文档「必须测试的场景」里可以离线复现的那些。这些只验证状态机逻辑，代替不了真实动作测试
（真实数据的回放见 tools/replay.py --exercise）。
"""
from __future__ import annotations

import dataclasses
import math
import unittest

from config import AppConfig
from exercise_manager import ExerciseManager
from exercises.base import ArmState
from exercises.lateral_raise import LateralRaiseRecognizer
from pipeline import PosePipeline
from tests.synthetic import Trajectory, frame_times, irregular_times, make_keypoints, make_sequence

REST = 12.0
SCALE = 120.0
TOP_HOLD_START = 2.2  # 默认动作（1.0 秒开始、1.2 秒抬起）到达顶峰的时刻
ARM_FAILURES = ("ABORTED_BEFORE_TOP", "TOO_FAST", "TOO_SLOW", "KEYPOINT_LOST")


def rep_knots(t0: float, n: int, peak=88.0, up=1.2, hold=0.3, down=1.2, rest=0.8, lag=0.0):
    """n 次动作的轨迹关键点：底部 → 顶峰 → 保持 → 底部。lag 让这一侧比另一侧晚开始。"""
    knots, t = [], t0
    for _ in range(n):
        start = t + lag
        knots += [(start, REST), (start + up, peak), (start + up + hold, peak), (start + up + hold + down, REST)]
        t += up + hold + down + rest
    return knots


def symmetric(n=1, **kw):
    knots = [(0.0, REST)] + rep_knots(1.0, n, **kw)
    return Trajectory(knots), Trajectory(knots), knots[-1][0] + 1.5


def pose_rep(raise_deg, elbow_deg):
    """一次指定抬举角和肘角的动作（左右对称），用来构造不标准的姿势。"""
    raise_line = Trajectory([(0.0, REST), (1.0, REST), (2.2, raise_deg), (2.5, raise_deg), (3.7, REST)])
    elbow_line = Trajectory([(0.0, 170.0), (1.0, 170.0), (2.2, elbow_deg), (2.5, elbow_deg), (3.7, 170.0)])
    return (raise_line, elbow_line), (raise_line, elbow_line)


def run(left, right, duration, times=None, edit=None, config=None, body=None):
    """走完整链路（坐标 → 特征 → 状态机）。edit(t, kps) 可以逐帧改关键点，返回 None 表示这一帧没检测到人。"""
    config = config or AppConfig()
    sequence = make_sequence(times or frame_times(duration, 30.0), left, right, center=(320.0, 240.0), scale=SCALE,
                             **(body or {}))
    if edit is not None:
        sequence = [(t, edit(t, kps)) for t, kps in sequence]
    pipeline = PosePipeline(config)
    manager = ExerciseManager(config)
    manager.start_exercise("lateral_raise")
    events, states = [], []
    for t, kps in sequence:
        events += manager.process(pipeline.process_keypoints(kps, t, 480.0).features)
        states.append(manager.state())
    return events, states, manager


class Result:
    def __init__(self, events, states, manager):
        self.events, self.states, self.manager = events, states, manager
        self.count = len(events)
        # 逐臂的「放弃原因」和协调器的「作废原因」，各出现过几次
        self.arm_failures = {}
        self.rejects = []
        previous = {"left": None, "right": None}
        last_reason = None
        for state in states:
            for side in ("left", "right"):
                reason = state[f"{side}_reason"]
                if reason != previous[side]:
                    if reason in ARM_FAILURES:
                        self.arm_failures[(side, reason)] = self.arm_failures.get((side, reason), 0) + 1
                    previous[side] = reason
            if state["reason"] != last_reason:
                if state["reason"] not in ("", "COUNTED"):
                    self.rejects.append(state["reason"])
                last_reason = state["reason"]


def scenario(left, right, duration, **kw):
    return Result(*run(left, right, duration, **kw))


class TestLateralRaiseScenarios(unittest.TestCase):
    def assertCount(self, result, expected):
        self.assertEqual(result.count, expected, msg=f"arms {result.arm_failures}, rejects {result.rejects}")

    def test_standard_reps(self):
        result = scenario(*symmetric(3))
        self.assertCount(result, 3)
        self.assertEqual([e.rep_count for e in result.events], [1, 2, 3])
        self.assertEqual(len({e.event_id for e in result.events}), 3)
        for event in result.events:
            self.assertLess(event.start_ts, event.top_ts)
            self.assertLess(event.top_ts, event.end_ts)
            self.assertTrue(0.8 <= event.end_ts - event.start_ts <= 2.7)
            payload = event.to_dict()
            self.assertEqual(payload["type"], "rep_completed")
            self.assertTrue(payload["event_id"] and payload["exercise"] == "lateral_raise")

    def test_half_rep_and_insufficient_amplitude(self):
        self.assertCount(scenario(*symmetric(1, peak=55.0)), 0)  # 没过起始线多少就回去
        self.assertCount(scenario(*symmetric(1, peak=68.0)), 0)  # 抬举幅度不足：没到顶峰
        result = scenario(*symmetric(1, peak=68.0))
        self.assertEqual(result.arm_failures.get(("left", "ABORTED_BEFORE_TOP")), 1)

    def test_raise_without_lowering(self):
        hold = Trajectory([(0.0, REST), (1.0, REST), (2.2, 88.0), (6.0, 88.0)])
        result = scenario(hold, hold, 6.0)
        self.assertCount(result, 0)
        self.assertEqual(result.states[-1]["left_state"], "TOP")

    def test_long_hold_then_lower_still_counts_once(self):
        knots = [(0.0, REST), (1.0, REST), (2.2, 88.0), (5.2, 88.0), (6.4, REST)]
        self.assertCount(scenario(Trajectory(knots), Trajectory(knots), 7.5), 1)

    def test_too_fast_and_too_slow(self):
        fast = scenario(*symmetric(1, up=0.25, hold=0.15, down=0.25))
        self.assertCount(fast, 0)
        self.assertEqual(fast.arm_failures.get(("left", "TOO_FAST")), 1)
        self.assertEqual(fast.arm_failures.get(("right", "TOO_FAST")), 1)
        # 抬到位后一直举着不放下：从越过起始线算起超过 10 秒，判「太慢」，这次作废
        held = Trajectory([(0.0, REST), (1.0, REST), (2.2, 88.0), (15.0, 88.0)])
        slow = scenario(held, held, 15.5)
        self.assertCount(slow, 0)
        self.assertEqual(slow.arm_failures.get(("left", "TOO_SLOW")), 1)
        self.assertEqual(slow.arm_failures.get(("right", "TOO_SLOW")), 1)
        # 只有一臂举着不放、另一臂正常放下：等满同步窗口后作废，原因指向没完成的那一臂
        left, right, _ = symmetric(1)
        one_arm = scenario(held, right, 15.5)
        self.assertCount(one_arm, 0)
        self.assertEqual(one_arm.rejects, ["LEFT_ARM_INCOMPLETE"])

    def test_arms_out_of_sync(self):
        late = Trajectory([(0.0, REST)] + rep_knots(1.0, 1, lag=1.5))
        on_time = Trajectory([(0.0, REST)] + rep_knots(1.0, 1))
        result = scenario(on_time, late, 6.5)
        self.assertCount(result, 0)
        self.assertTrue(any(r in ("RIGHT_ARM_NOT_STARTED", "START_SYNC_EXCEEDED") for r in result.rejects))

    def test_small_time_difference_is_allowed(self):
        left = Trajectory([(0.0, REST)] + rep_knots(1.0, 1))
        right = Trajectory([(0.0, REST)] + rep_knots(1.0, 1, lag=0.3))
        self.assertCount(scenario(left, right, 5.5), 1)

    def test_single_arm_does_not_count(self):
        left = Trajectory([(0.0, REST)] + rep_knots(1.0, 2))
        self.assertCount(scenario(left, Trajectory([(0.0, REST)]), 7.5), 0)
        self.assertEqual(scenario(left, Trajectory([(0.0, REST)]), 7.5).rejects, ["RIGHT_ARM_NOT_STARTED"] * 2)

    def test_tolerant_mode_counts_when_one_arm_does_not_keep_up(self):
        """容错开关打开：一臂完整做完就算一次，另一臂没跟上不算漏；关着（默认）仍然要求两臂都做完。"""
        base = AppConfig()
        tolerant = dataclasses.replace(base, timing=dataclasses.replace(base.timing, single_arm_counts=True))
        left = Trajectory([(0.0, REST)] + rep_knots(1.0, 2))
        still = Trajectory([(0.0, REST)])
        self.assertCount(scenario(left, still, 7.5), 0)
        self.assertCount(scenario(left, still, 7.5, config=tolerant), 2)
        late = Trajectory([(0.0, REST)] + rep_knots(1.0, 1, lag=1.5))
        on_time = Trajectory([(0.0, REST)] + rep_knots(1.0, 1))
        self.assertCount(scenario(on_time, late, 6.5), 0)
        self.assertCount(scenario(on_time, late, 6.5, config=tolerant), 1)  # 晚的那一臂被作废重来，不会记两次

    def test_keypoint_loss_short_is_tolerated_long_is_not(self):
        left, right, duration = symmetric(2, hold=0.5)

        def hide_left_wrist(window):
            def edit(t, kps):
                if window[0] <= t < window[1]:
                    kps = kps.copy()
                    kps[9, 2] = 0.05
                return kps
            return edit

        short = scenario(left, right, duration, edit=hide_left_wrist((TOP_HOLD_START + 0.05, TOP_HOLD_START + 0.25)))
        self.assertCount(short, 2)
        # 已经开始抬、还没到顶就丢了 0.8 秒（默认容错 0.5 秒）：这次作废，回来重新确认底部后第二次才算
        long = scenario(left, right, duration, edit=hide_left_wrist((1.75, 2.6)))
        self.assertCount(long, 1)
        self.assertEqual(long.arm_failures.get(("left", "KEYPOINT_LOST")), 1)

    def test_keypoint_loss_after_the_top_still_counts(self):
        # 到顶之后手腕看不见 0.8 秒：动作已经做完了。手放出画面是常事，不能因此漏记
        left, right, duration = symmetric(2, hold=0.5)

        def hide_left_wrist(t, kps):
            if TOP_HOLD_START <= t < TOP_HOLD_START + 0.8:
                kps = kps.copy()
                kps[9, 2] = 0.05
            return kps

        result = scenario(left, right, duration, edit=hide_left_wrist)
        self.assertCount(result, 2)
        self.assertNotIn(("left", "KEYPOINT_LOST"), result.arm_failures)

    def test_arms_out_of_sight_at_the_bottom_do_not_lose_reps(self):
        # 放到底时两只手腕都放出画面，再出现时已经在往上抬：上一次照算，下一次不用等「看见底部」
        left, right, duration = symmetric(2)

        def hide_wrists(t, kps):
            if 3.6 <= t < 5.0:
                kps = kps.copy()
                kps[9, 2] = kps[10, 2] = 0.05
            return kps

        result = scenario(left, right, duration, edit=hide_wrists)
        self.assertCount(result, 2)
        self.assertEqual(result.arm_failures, {})

    def test_low_frame_rate_still_counts(self):
        # 每秒只有 5～6 帧（机器用电池时会这样）：顶峰、底部都只落在一两帧上，照样数得上
        base = AppConfig()
        relaxed = dataclasses.replace(base, timing=dataclasses.replace(
            base.timing, min_rep_duration=0.35, min_phase_duration=0.05, confirm_time=0.05, bottom_confirm_time=0.07, top_hold_duration=0.03))
        knots = [(0.0, REST)] + rep_knots(1.0, 2, up=0.5, hold=0.1, down=0.6, rest=0.5)
        line, duration = Trajectory(knots), knots[-1][0] + 1.5
        for fps in (6.0, 5.0):
            self.assertCount(scenario(line, line, duration, times=frame_times(duration, fps), config=relaxed), 2)

    def test_body_movement_does_not_matter(self):
        left, right, duration = symmetric(2)

        def sway(t, kps):
            return make_keypoints(center=(320.0 + 25.0 * math.sin(4.0 * t), 240.0 + 10.0 * math.cos(3.0 * t)),
                                  left_arm=(left(t), 170.0), right_arm=(right(t), 170.0), scale=SCALE)

        self.assertCount(scenario(left, right, duration, edit=sway), 2)

    def test_person_leaves_and_comes_back(self):
        left, right, duration = symmetric(2)
        result = scenario(left, right, duration, edit=lambda t, kps: None if 2.3 <= t < 3.4 else kps)
        self.assertCount(result, 1)  # 离场时的那次作废，回来重新确认底部后第二次才算

    def test_jitter_near_bottom_and_top(self):
        bottom_jitter = Trajectory([(0.0, 40.0)] + [(0.15 * i, 55.0 if i % 2 else 40.0) for i in range(1, 21)])
        self.assertCount(scenario(bottom_jitter, bottom_jitter, 3.5), 0)
        knots = [(0.0, REST), (1.0, REST), (2.2, 78.0)]
        knots += [(2.2 + 0.15 * i, 70.0 if i % 2 else 80.0) for i in range(1, 21)]  # 在顶峰线附近抖 3 秒
        knots += [(5.9, 76.0), (7.1, REST)]
        top_jitter = Trajectory(knots)
        self.assertCount(scenario(top_jitter, top_jitter, 8.0), 1)  # 不会因为抖动重复计数

    def test_single_frame_spike_cannot_count(self):
        rest = Trajectory([(0.0, REST)])

        def spike(t, kps):
            if abs(t - 2.0) < 0.02:
                return make_keypoints(left_arm=(90.0, 170.0), right_arm=(90.0, 170.0), scale=SCALE)
            return kps

        self.assertCount(scenario(rest, rest, 4.0, edit=spike), 0)

    def test_dropped_and_irregular_frames(self):
        left, right, duration = symmetric(2)
        self.assertCount(scenario(left, right, duration, times=irregular_times(duration, 30.0, 0.5, 0.15, seed=3)), 2)

    def test_bouncing_at_mid_height_is_still_one_cycle(self):
        # 降到一半（45 度，没回到底部）又抬回去：属于同一个周期，最后放下只算一次
        knots = [(0.0, REST), (1.0, REST), (2.2, 88.0), (2.5, 88.0), (3.0, 45.0), (3.3, 45.0),
                 (4.0, 88.0), (4.3, 88.0), (5.5, REST)]
        self.assertCount(scenario(Trajectory(knots), Trajectory(knots), 7.0), 1)

    def test_top_requires_elbow_and_wrist_level(self):
        # 上臂到位、手腕也在肩部高度附近，但前臂明显翘起（腕比肘高 0.38 个肩宽）：肘腕不在同一水平面，不算
        self.assertCount(scenario(*pose_rep(80.0, 170.0), 5.0), 1)
        self.assertCount(scenario(*pose_rep(80.0, 140.0), 5.0), 0)

    def test_forearm_hanging_down_is_not_a_rep(self):
        # 上臂抬到水平但前臂垂下去（手腕比肩低 0.6 个肩宽）：手腕没有到达肩部高度，不算
        self.assertCount(scenario(*pose_rep(80.0, 100.0), 5.0, body={"curl": -1.0}), 0)

    def test_wrist_not_reaching_shoulder_height_is_not_a_rep(self):
        # 整条手臂只抬到 65 度：手腕还在肩线下方 0.6 个肩宽，没到肩部高度
        self.assertCount(scenario(*symmetric(1, peak=65.0)), 0)


class TestManagerAndMachines(unittest.TestCase):
    def test_display_names_and_restart(self):
        recognizer = LateralRaiseRecognizer(AppConfig())
        left, right, duration = symmetric(1)
        pipeline = PosePipeline(AppConfig())  # 带状态的同一条链路，否则没有速度
        reached = set()
        for t, kps in make_sequence(frame_times(duration, 30.0), left, right, scale=SCALE):
            recognizer.update(pipeline.process_keypoints(kps, t, 480.0).features)
            output = recognizer.output()
            reached.add((output.left_state, output.right_state, output.bilateral_state))
        self.assertIn(("LIFTING", "LIFTING", "WAITING_FOR_TOP"), reached)
        self.assertIn(("TOP", "TOP", "WAITING_FOR_COMPLETION"), reached)
        self.assertEqual(recognizer.rep_count, 1)
        self.assertEqual(recognizer._left.state, ArmState.BOTTOM)
        recognizer.reset()
        self.assertEqual(recognizer.rep_count, 0)

    def test_pause_freezes_and_resume_restarts_cycles(self):
        config = AppConfig()
        left, right, duration = symmetric(2)
        pipeline = PosePipeline(config)
        manager = ExerciseManager(config)
        manager.start_exercise("lateral_raise")
        events = []
        for t, kps in make_sequence(frame_times(duration, 30.0), left, right, scale=SCALE):
            if 2.3 <= t < 3.5:  # 在顶峰时暂停 1.2 秒
                manager.pause()
            features = pipeline.process_keypoints(kps, t, 480.0).features
            events += manager.process(features)
            if manager.status == "paused" and t >= 3.5 - 1e-9:
                manager.resume()
        self.assertEqual(len(events), 1)  # 被暂停打断的那次不算，第二次算
        self.assertEqual(manager.stop()["rep_count"], 1)
        self.assertEqual(manager.status, "idle")
        self.assertEqual(manager.process(features), [])
        manager.start_exercise("lateral_raise")
        self.assertEqual(manager.state()["rep_count"], 0)

    def test_unknown_exercise_or_mode_rejected(self):
        manager = ExerciseManager(AppConfig())
        with self.assertRaises(ValueError):
            manager.start_exercise("squat")
        with self.assertRaises(ValueError):
            manager.start_exercise("lateral_raise", mode="unilateral")


if __name__ == "__main__":
    unittest.main()
