"""特征调试工具的渲染测试：不开摄像头，用合成关键点把面板和叠加画面走一遍。

有效姿态（骨架、坐标轴、L/R 标记、数值）和无效姿态两条路径都要能画出来、不报错。
"""
from __future__ import annotations

import unittest
from collections import defaultdict

import numpy as np

from config import AppConfig
from pipeline import PosePipeline
from tests.synthetic import Trajectory, frame_times, make_keypoints, make_sequence
from tools import feature_debug as tool


def _blank(width=1280, height=720):
    return np.full((height, width, 3), 30, dtype=np.uint8)


def _render(pipeline, stats, means, keypoints, timestamp, label="camera 0", counting=None):
    frame = pipeline.process_keypoints(keypoints, timestamp, 480.0, subject_id=1)
    stats.add(frame, 31.0)
    for side in tool.SIDES:
        arm = getattr(frame.features, side)
        if arm.valid:
            for key, metric in tool.MEAN_METRICS:
                means[f"{side}.{key}"].add(timestamp, getattr(arm, metric))
    lines = tool.panel_lines(frame, stats, means, True, label, stats.processed, False, counting=counting)
    display = tool.compose(tool.draw_frame(_blank(), frame, True), lines)  # 画面 + 右侧单独一栏的数值面板
    return frame, lines, display


class TestFeatureDebugRendering(unittest.TestCase):
    def test_valid_pose_renders_numbers_and_overlay(self):
        config = AppConfig()
        pipeline, stats = PosePipeline(config), tool.RunStats()
        means = defaultdict(lambda: tool.RecentMean(1.0))
        motion = Trajectory([(0.0, 10.0), (1.0, 90.0), (1.5, 90.0), (2.5, 10.0)])
        for t, kps in make_sequence(frame_times(1.3, 30.0), motion, center=(320.0, 240.0), scale=90.0):
            frame, lines, display = _render(pipeline, stats, means, kps, t)  # 停在顶峰保持段
        self.assertEqual(display.shape[0], 720)
        self.assertGreater(display.shape[1], 1280)  # 右侧多出来一栏放数值面板
        self.assertIn("POSE: OK", lines[2])
        self.assertTrue(any("raise angle" in line and "POSE_INVALID" not in line for line in lines))
        self.assertTrue(any("axes from shoulder->hip" in line for line in lines))  # 髋在画面里：用肩到髋当纵轴
        self.assertGreater(frame.features.left.raise_angle, 85.0)

    def test_seated_pose_renders_with_shoulder_line_axes(self):
        config = AppConfig()
        pipeline, stats = PosePipeline(config), tool.RunStats()
        means = defaultdict(lambda: tool.RecentMean(1.0))
        seated = make_keypoints(hidden=(11, 12, 13, 14, 15, 16), left_arm=(90, 170), right_arm=(90, 170), scale=120.0)
        frame, lines, display = _render(pipeline, stats, means, seated, 0.0)
        self.assertIn("POSE: OK", lines[2])
        self.assertTrue(any("axes from shoulder line (seated)" in line for line in lines))
        self.assertEqual(display.shape[0], 720)
        self.assertGreater(display.shape[1], 1280)  # 右侧多出来一栏放数值面板

    def test_hints_and_guide(self):
        config = AppConfig()
        pipeline, stats = PosePipeline(config), tool.RunStats()
        means = defaultdict(lambda: tool.RecentMean(1.0))
        _, lines, _ = _render(pipeline, stats, means, None, 0.0)
        self.assertTrue(any("画面里没有人" in line for line in lines))
        seated_no_arms = make_keypoints(scale=120.0, hidden=(7, 8, 9, 10, 11, 12))
        frame, lines, _ = _render(pipeline, stats, means, seated_no_arms, 1.0)
        self.assertTrue(frame.pose_valid)
        self.assertTrue(any("手臂不在画面里" in line for line in lines))

        guide = tool.Guide(tool.GUIDED_STAGES)
        self.assertTrue(guide.update(frame, 2.0)[0].startswith("请就位"))  # 手臂不可见：一直等
        ready = make_keypoints(scale=120.0, hidden=(11, 12), left_arm=(20, 170), right_arm=(20, 170))
        ready_frame, _, _ = _render(pipeline, stats, means, ready, 3.0)
        self.assertIn("保持不动", guide.update(ready_frame, 3.0)[1])
        self.assertTrue(guide.update(ready_frame, 4.9)[0].startswith("请就位"))  # 还没稳满 2 秒
        self.assertTrue(guide.update(ready_frame, 5.0)[0].startswith("[1/9]"))  # 稳住 2 秒后进入第一阶段
        self.assertTrue(guide.update(ready_frame, 12.9)[0].startswith("[1/9]"))
        self.assertTrue(guide.update(ready_frame, 13.0)[0].startswith("[2/9]"))  # 每个静止姿势 8 秒
        self.assertEqual(len(tool.GUIDED_STAGES), 9)

    def test_text_fits_and_chinese_font(self):
        self.assertEqual(tool.fit_size("abc", 1000, 20), 20)  # 放得下就不缩
        self.assertLess(tool.fit_size("很长的提示文字" * 30, 300, 24), 24)  # 放不下就缩小
        if tool._font(16) is not None:
            self.assertGreater(tool.text_width("侧平举", 16), 0)

    def test_compose_puts_panel_beside_the_video(self):
        video = np.zeros((480, 640, 3), np.uint8)
        video[240, 320] = (255, 255, 255)
        canvas = tool.compose(video, ["hello", "世界"])
        self.assertEqual(canvas.shape, (480, 640 + int(640 * 0.86), 3))
        self.assertTrue((canvas[:, :640][240, 320] == 255).all())  # 画面本身没被面板盖住
        if tool._font(12) is not None:
            self.assertGreater(int(canvas[:, 640:].sum()), 0)  # 面板一栏里有文字

    def test_counting_lines(self):
        config = AppConfig()
        pipeline, stats = PosePipeline(config), tool.RunStats()
        means = defaultdict(lambda: tool.RecentMean(1.0))
        _, lines, _ = _render(pipeline, stats, means, make_keypoints(scale=120.0), 0.0)
        self.assertFalse(any("正在计数" in line for line in lines))
        counting = {"exercise": "lateral_raise", "rep_count": 2, "left_state": "LIFTING", "right_state": "BOTTOM",
                    "bilateral_state": "WAITING_FOR_TOP", "reason": "", "left_reason": "STARTED",
                    "right_reason": "BOTTOM_CONFIRMED"}
        _, lines, _ = _render(pipeline, stats, means, make_keypoints(scale=120.0), 0.1, counting=counting)
        text = "\n".join(lines)
        self.assertIn("已完成 2 次", text)
        self.assertIn("左臂 LIFTING", text)
        self.assertIn("空格 停止计数", text)

    def test_invalid_pose_shows_reason(self):
        config = AppConfig()
        pipeline, stats = PosePipeline(config), tool.RunStats()
        means = defaultdict(lambda: tool.RecentMean(1.0))
        _render(pipeline, stats, means, None, 0.0)
        frame, lines, display = _render(pipeline, stats, means, None, 1.0)
        self.assertEqual(frame.pose.reason.value, "NO_PERSON")
        self.assertIn("POSE: NO_PERSON", lines[2])
        self.assertIn("POSE_INVALID", "\n".join(lines))
        self.assertIn("--", lines[10])  # 抬举角那一行没有数值
        self.assertEqual(display.shape[0], 720)
        self.assertGreater(display.shape[1], 1280)  # 右侧多出来一栏放数值面板

    def test_fmt_handles_none_and_nan(self):
        self.assertEqual(tool.fmt(None), "--")
        self.assertEqual(tool.fmt(float("nan")), "--")
        self.assertEqual(tool.fmt(1.234, 2), "1.23")

    def test_recent_mean_window(self):
        mean = tool.RecentMean(1.0)
        mean.add(0.0, 10.0)
        mean.add(0.5, 20.0)
        self.assertAlmostEqual(mean.value(), 15.0)
        mean.add(1.2, 40.0)  # t=0 的样本已经出了 1 秒窗口
        self.assertAlmostEqual(mean.value(), 30.0)
        mean.add(1.3, float("nan"))  # NaN 不计入
        self.assertAlmostEqual(mean.value(), 30.0)


if __name__ == "__main__":
    unittest.main()
