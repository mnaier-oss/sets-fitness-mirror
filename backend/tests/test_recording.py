"""录制与回放的往返测试：录下来的东西必须能把识别过程原样重跑一遍。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from config import AppConfig
from pipeline import PosePipeline
from pose_processor import PersonDetection, PoseReason
from recording import RecordingWriter, make_header, read_recording, record_to_keypoints
from tests.synthetic import Trajectory, frame_times, make_keypoints, make_sequence

METRICS = ("raise_angle", "elbow_angle", "wrist_height", "wrist_outward", "raise_velocity", "wrist_height_velocity")


def _box(keypoints: np.ndarray) -> tuple[float, float, float, float]:
    visible = keypoints[:, 2] >= 0.5
    return (float(keypoints[visible, 0].min()), float(keypoints[visible, 1].min()),
            float(keypoints[visible, 0].max()), float(keypoints[visible, 1].max()))


class TestRecordingRoundTrip(unittest.TestCase):
    def test_round_trip_reproduces_features(self):
        config = AppConfig()
        motion = Trajectory([(0.0, 10.0), (0.5, 70.0), (1.0, 10.0)])
        sequence = make_sequence(frame_times(1.0, 30.0), motion, center=(320.0, 240.0), scale=100.0)
        sequence[10] = (sequence[10][0], None)  # 中间有一帧没检测到人
        pipeline = PosePipeline(config)  # 带状态的同一条链路：平滑和速度都算在内
        original = [pipeline.process_keypoints(kps, t, 480.0, subject_id=1) for t, kps in sequence]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rec.jsonl"
            writer = RecordingWriter(path, make_header(640, 480, config, {"tool": "test"}))
            for frame, (_, kps) in zip(original, sequence):
                writer.write(frame.pose, frame.subject_id, 0.9 if kps is not None else None)
            writer.close()
            text = path.read_text(encoding="utf-8")
            header, records = read_recording(path)

        self.assertEqual(writer.frames, len(sequence))
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        for key in ("image", "pose_config", "keypoint_order", "created_at", "tool"):
            self.assertIn(key, header)
        for key in ("t", "wall", "subject_id", "subject_confidence", "keypoints", "bbox", "valid", "reason", "frame"):
            self.assertIn(key, records[0])
        self.assertIsNone(records[10]["keypoints"])
        self.assertEqual(records[10]["reason"], PoseReason.NO_PERSON.value)
        self.assertIsNotNone(records[0]["frame"]["shoulder_width"])

        pipeline = PosePipeline(config)
        replayed = [pipeline.process_keypoints(record_to_keypoints(r), float(r["t"]), 480.0,
                                                tuple(r["bbox"]) if r["bbox"] else None, int(r["subject_id"]))
                    for r in records]
        for before, after in zip(original, replayed):
            self.assertEqual(before.pose.valid, after.pose.valid)
            self.assertEqual(before.pose.reason, after.pose.reason)
            for side in ("left", "right"):
                a, b = getattr(before.features, side), getattr(after.features, side)
                for metric in METRICS:
                    # 录制文件里坐标保留 4 位小数，重放的误差应当停留在舍入量级。
                    # equal_nan：两边都是 NaN 算一致（比如第一帧没有速度），一边 NaN 一边有值则算不一致
                    np.testing.assert_allclose(getattr(a, metric), getattr(b, metric), rtol=0, atol=1e-3,
                                               equal_nan=True, err_msg=f"{side} {metric} at t={before.timestamp}")


class TestPipeline(unittest.TestCase):
    def test_lock_keeps_the_subject_and_gives_up_after_the_hold(self):
        config = AppConfig()
        big = make_keypoints(center=(320.0, 240.0), scale=90.0)
        small = make_keypoints(center=(600.0, 60.0), scale=12.0)
        pipeline = PosePipeline(config)
        first = pipeline.process([PersonDetection(big, 0.9, _box(big))], 0.0, 480.0)
        self.assertEqual(first.subject_id, 1)
        self.assertTrue(first.pose_valid)
        np.testing.assert_allclose(first.pose.keypoints_px, big[:, :2])
        self.assertEqual(pipeline.process([], 0.04, 480.0).pose.reason, PoseReason.NO_PERSON)
        # 人不见了，角落里只剩一个很小的检测（像背景里的人物照片）：跟丢后先空等，不把它当成训练者
        second = pipeline.process([PersonDetection(small, 0.7, _box(small))], 0.08, 480.0)
        self.assertEqual(second.subject_id, 1)
        self.assertEqual(second.pose.reason, PoseReason.NO_PERSON)
        # 等满之后重新选人：这时角落里的小检测才算新的一次出现
        third = pipeline.process([PersonDetection(small, 0.7, _box(small))], 1.2, 480.0)
        self.assertEqual(third.subject_id, 2)
        self.assertEqual(third.pose.reason, PoseReason.TRUNK_TOO_SHORT)


if __name__ == "__main__":
    unittest.main()
