"""params.json 本身的一致性，以及「线上实际参数」下的冒烟测试。

其余测试都用内置默认值，调 params.json 不会让它们失败——参数写坏了要靠这里发现。
"""
from __future__ import annotations

import unittest

from config import load_config
from exercise_manager import ExerciseManager
from exercises.lateral_raise import LateralRaiseRules
from exercises.shoulder_press import ShoulderPressRules
from pipeline import PosePipeline
from tests.synthetic import frame_times, make_sequence
from tests.test_lateral_raise import SCALE, symmetric
from tests.test_shoulder_press import press


def run(name: str, fps: float, left, right, duration: float) -> int:
    """用线上参数把一段合成动作按 fps 喂进去，返回记了几次。"""
    config = load_config()
    pipeline, manager = PosePipeline(config), ExerciseManager(config)
    manager.start_exercise(name)
    events = []
    for t, keypoints in make_sequence(frame_times(duration, fps), left, right, center=(320.0, 240.0), scale=SCALE):
        events += manager.process(pipeline.process_keypoints(keypoints, t, 480.0).features)
    return len(events)


def full_reps(name: str, fps: float, speed: float, reps: int = 3) -> int:
    """reps 次完整的动作：上行、下行各 speed 秒，顶上停 0.1 秒，间隔 0.45 秒。"""
    generate = press if name == "shoulder_press" else symmetric
    return run(name, fps, *generate(reps, up=speed, hold=0.10, down=speed, rest=0.45))


def partial_rep(name: str, fps: float, speed: float) -> int:
    """一次没做到位的动作：侧平举只抬到 48 度，推肩手腕只到 0.94。"""
    if name == "shoulder_press":
        return run(name, fps, *press(1, top=100.0, up=speed, hold=0.10, down=speed, rest=0.45))
    return run(name, fps, *symmetric(1, peak=48.0, up=speed, hold=0.10, down=speed, rest=0.45))


class TestParamsFile(unittest.TestCase):
    def test_leaving_the_top_happens_below_reaching_it(self):
        # 到顶的线必须高于离顶的线（滞回）。反过来写，停在两条线之间会来回切换状态。
        # 离顶线也不能压到底部线上，否则「离开顶」和「回到起点」分不开。
        config = load_config()
        self.assertLess(config.shoulder_press.top_exit_height, config.shoulder_press.top_height)
        self.assertLess(config.lateral_raise.top_exit_angle, config.lateral_raise.top_angle)
        self.assertGreater(config.shoulder_press.top_exit_height, config.shoulder_press.bottom_height)
        self.assertGreater(config.lateral_raise.top_exit_angle, config.lateral_raise.return_angle)
        lateral, press_rules = LateralRaiseRules(config.lateral_raise, "left"), ShoulderPressRules(config, "left")
        self.assertLess(lateral._cfg.top_exit_angle, lateral._cfg.top_angle)
        self.assertLess(press_rules._cfg.top_exit_height, press_rules._cfg.top_height)

    def test_full_reps_count_at_low_and_high_frame_rates(self):
        # 帧率低（机器用电池时只有 5 帧/秒）或动作快，线上参数下都要数得上
        for name in ("shoulder_press", "lateral_raise"):
            for fps, speed in ((5, 0.4), (8, 0.3), (15, 0.3), (30, 0.3)):
                with self.subTest(name=name, fps=fps, speed=speed):
                    self.assertEqual(full_reps(name, fps, speed), 3)

    def test_partial_reps_still_do_not_count(self):
        # 放宽之后，没做到位的仍然不能记
        for name in ("shoulder_press", "lateral_raise"):
            for fps in (5, 8, 30):
                with self.subTest(name=name, fps=fps):
                    self.assertEqual(partial_rep(name, fps, 0.4), 0)


if __name__ == "__main__":
    unittest.main()
