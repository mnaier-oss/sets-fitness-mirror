"""哑铃推肩识别器的合成数据场景测试。只验证状态机逻辑，真实动作测试见 tools/replay.py --exercise。"""
from __future__ import annotations

import unittest

from config import AppConfig
from exercise_manager import ExerciseManager
from pipeline import PosePipeline
from tests.synthetic import Trajectory, frame_times, make_sequence
from tests.test_lateral_raise import REST, SCALE, Result

BOTTOM, TOP = 88.0, 172.0  # 起始：上臂接近水平、前臂竖直（手腕在肩上方 0.8 个肩宽）；顶点：手臂几乎竖直


def press_knots(t0: float, n: int, top=TOP, bottom=BOTTOM, up=1.2, hold=0.3, down=1.2, rest=1.0, lag=0.0):
    """n 次推肩的轨迹关键点。"""
    knots, t = [], t0
    for _ in range(n):
        start = t + lag
        knots += [(start, bottom), (start + up, top), (start + up + hold, top), (start + up + hold + down, bottom)]
        t += up + hold + down + rest
    return knots


def press(n=1, elbow_gap=0.0, **kw):
    """左右对称的 n 次推肩。抬举角和肘角走同一条线时前臂保持竖直；
    elbow_gap 让顶点处的肘角比抬举角小这么多度（推到头顶但没伸直）。"""
    raise_knots = [(0.0, BOTTOM)] + press_knots(1.0, n, **kw)
    top = kw.get("top", TOP)
    elbow_knots = [(t, v - elbow_gap if v == top else v) for t, v in raise_knots]
    return (Trajectory(raise_knots), Trajectory(elbow_knots)), (Trajectory(raise_knots), Trajectory(elbow_knots)), \
        raise_knots[-1][0] + 1.5


def run_as(exercise: str, left, right, duration, edit=None) -> Result:
    """走完整链路，用指定的识别器。"""
    config = AppConfig()
    sequence = make_sequence(frame_times(duration, 30.0), left, right, center=(320.0, 240.0), scale=SCALE)
    pipeline = PosePipeline(config)
    manager = ExerciseManager(config)
    manager.start_exercise(exercise)
    events, states = [], []
    for t, kps in sequence:
        if edit is not None:
            kps = edit(t, kps)
        events += manager.process(pipeline.process_keypoints(kps, t, 480.0).features)
        states.append(manager.state())
    return Result(events, states, manager)


class TestShoulderPressScenarios(unittest.TestCase):
    def assertCount(self, result, expected):
        self.assertEqual(result.count, expected, msg=f"arms {result.arm_failures}, rejects {result.rejects}")

    def test_standard_presses(self):
        result = run_as("shoulder_press", *press(3))
        self.assertCount(result, 3)
        self.assertEqual([e.rep_count for e in result.events], [1, 2, 3])
        self.assertTrue(all(e.exercise == "shoulder_press" for e in result.events))
        states = {(s["left_state"], s["bilateral_state"]) for s in result.states}
        self.assertIn(("PRESSING", "WAITING_FOR_TOP"), states)
        self.assertIn(("TOP", "WAITING_FOR_COMPLETION"), states)

    def test_incomplete_lockout_is_not_a_press(self):
        # 推到头顶但肘没伸直（顶点处肘角 132 度）：不算
        result = run_as("shoulder_press", *press(1, elbow_gap=40.0))
        self.assertCount(result, 0)
        self.assertEqual(result.arm_failures.get(("left", "ABORTED_BEFORE_TOP")), 1)

    def test_half_range_is_not_a_press(self):
        # 只推到一半：上臂 130 度，肘角 130 度，手腕 1.54，没满足「肘伸直」
        self.assertCount(run_as("shoulder_press", *press(1, top=130.0)), 0)

    def test_forearm_toward_camera_blocks_the_top(self):
        # 顶点处前臂正对镜头，肘角不可信：推肩不能在肘角不可信时判顶峰
        left, right, duration = press(1)

        def shorten_forearm(t, kps):
            if 1.6 <= t <= 3.2:  # 手腕高过顶峰线的整段时间里（含开始下降），前臂都正对镜头
                kps = kps.copy()
                for elbow, wrist in ((7, 9), (8, 10)):
                    kps[wrist, :2] = kps[elbow, :2] + (kps[wrist, :2] - kps[elbow, :2]) * 0.1
            return kps

        result = run_as("shoulder_press", left, right, duration, edit=shorten_forearm)
        self.assertCount(result, 0)
        # 回落到底部被判作废后，计数锁保持已确认，之后再抬上去回落会再记一次作废：只断言至少有一次
        self.assertGreaterEqual(result.arm_failures.get(("right", "ABORTED_BEFORE_TOP"), 0), 1)

    def test_small_asymmetry_is_allowed(self):
        left, right, duration = press(1)
        line = Trajectory([(0.0, BOTTOM)] + press_knots(1.0, 1, lag=0.3))
        self.assertCount(run_as("shoulder_press", left, (line, line), duration + 0.3), 1)

    def test_arms_out_of_sync(self):
        left, _, duration = press(1)
        line = Trajectory([(0.0, BOTTOM)] + press_knots(1.0, 1, lag=1.5))
        result = run_as("shoulder_press", left, (line, line), duration + 1.5)
        self.assertCount(result, 0)
        self.assertTrue(result.rejects)

    def test_single_arm_does_not_count(self):
        left, _, duration = press(1)
        still = (Trajectory([(0.0, BOTTOM)]), Trajectory([(0.0, BOTTOM)]))
        result = run_as("shoulder_press", left, still, duration)
        self.assertCount(result, 0)
        self.assertEqual(result.rejects, ["RIGHT_ARM_NOT_STARTED"])

    def test_exercises_do_not_count_each_other(self):
        # 侧平举的动作喂给推肩识别器：手臂自然下垂不是推肩的底部（肘是伸直的）
        lateral = Trajectory([(0.0, REST), (1.0, REST), (2.2, 88.0), (2.5, 88.0), (3.7, REST), (5.0, REST)])
        straight = (lateral, Trajectory([(0.0, 170.0)]))
        self.assertCount(run_as("shoulder_press", straight, straight, 5.0), 0)
        # 推肩的动作喂给侧平举识别器：顶点处手腕远高于肩部，不是侧平举
        self.assertCount(run_as("lateral_raise", *press(1)), 0)


if __name__ == "__main__":
    unittest.main()
