"""第一、二层的合成数据测试：人体局部坐标系、有效性检查、平滑、运动特征、速度。

这些测试只验证几何和数值逻辑是否符合设计，代替不了真实摄像头测试。
运行（在 backend 目录下）：
    python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import json
import math
import unittest
from dataclasses import replace

import numpy as np

from config import AppConfig
from exercise_features import FeatureExtractor, FeatureReason, ScalarEma, wrap180
from pose_processor import PersonDetection, PoseProcessor, PoseReason, SubjectTracker
from tests.synthetic import FOREARM, UPPER_ARM, Trajectory, frame_times, irregular_times, make_keypoints, make_sequence

H = 480.0  # 画面高度


def run_features(sequence, config=None):
    """关键点序列 → 特征序列，走和真实链路相同的两层。"""
    config = config or AppConfig()
    pose_processor = PoseProcessor(config.pose)
    extractor = FeatureExtractor(config)
    return [extractor.update(pose_processor.process(kps, t, H)) for t, kps in sequence]


def single_frame(**kwargs):
    pose = PoseProcessor(AppConfig().pose).process(make_keypoints(**kwargs), 0.0, H)
    return FeatureExtractor(AppConfig()).update(pose)


def linear(v0: float, slope: float):
    return lambda t: v0 + slope * t


class TestLocalCoordinates(unittest.TestCase):
    def test_invariant_to_position_and_scale(self):
        # 同一个姿势放在画面不同位置、离镜头远近不同，局部坐标必须完全一样
        a = make_keypoints(center=(320, 240), scale=60, left_arm=(60, 150), right_arm=(120, 140))
        b = make_keypoints(center=(900, 100), scale=150, left_arm=(60, 150), right_arm=(120, 140))
        processor = PoseProcessor(AppConfig().pose)
        first = processor.process(a, 0.0, H)
        second = processor.process(b, 1.0, H)
        self.assertTrue(first.valid and second.valid)
        np.testing.assert_allclose(first.local, second.local, atol=1e-9)

    def test_axes_point_the_right_way(self):
        pose = PoseProcessor(AppConfig().pose).process(make_keypoints(), 0.0, H)
        self.assertEqual(pose.reason, PoseReason.OK)
        self.assertAlmostEqual(pose.local[6, 0], 0.5, places=6)  # 右肩在横轴正方向：横轴指向人体右侧
        self.assertAlmostEqual(pose.local[5, 0], -0.5, places=6)
        self.assertAlmostEqual(pose.local[11, 1], 1.45, places=6)  # 髋在肩下方：纵轴向下为正
        self.assertLess(pose.local[0, 1], 0.0)  # 鼻子在肩上方

    def test_rejects_missing_shoulders(self):
        processor = PoseProcessor(AppConfig().pose)
        self.assertEqual(processor.process(make_keypoints(hidden=(5, 6)), 1.0, H).reason, PoseReason.SHOULDER_NOT_VISIBLE)
        self.assertEqual(processor.process(None, 2.0, H).reason, PoseReason.NO_PERSON)

    def test_seated_pose_works_without_hips(self):
        # 坐姿：髋和腿都不在画面里，纵轴退回到「垂直于肩线」，特征照常算得出来
        seated = make_keypoints(hidden=(11, 12, 13, 14, 15, 16), left_arm=(90, 170), right_arm=(90, 170), scale=120.0)
        pose = PoseProcessor(AppConfig().pose).process(seated, 0.0, H)
        self.assertTrue(pose.valid)
        self.assertEqual(pose.frame.axis_source, "shoulders")
        self.assertTrue(math.isnan(pose.frame.trunk_length))
        features = FeatureExtractor(AppConfig()).update(pose)
        self.assertAlmostEqual(features.left.raise_angle, 90.0, places=4)
        self.assertAlmostEqual(features.left.wrist_outward, 1.0 + 0.77 * math.sin(math.radians(100.0)), places=4)

    def test_seated_axes_follow_the_shoulder_line(self):
        # 摄像头或两肩歪 15°：纵轴跟着肩线转，抬举角不受影响
        tilted = make_keypoints(hidden=(11, 12, 13, 14, 15, 16), tilt_deg=15, left_arm=(90, 170), right_arm=(90, 170),
                                scale=120.0)
        pose = PoseProcessor(AppConfig().pose).process(tilted, 0.0, H)
        self.assertTrue(pose.valid)
        self.assertAlmostEqual(FeatureExtractor(AppConfig()).update(pose).left.raise_angle, 90.0, places=4)
        too_much = make_keypoints(hidden=(11, 12, 13, 14, 15, 16), tilt_deg=50, scale=120.0)
        self.assertEqual(PoseProcessor(AppConfig().pose).process(too_much, 0.0, H).reason, PoseReason.SHOULDERS_TILTED)

    def test_seated_size_floor_uses_frame_width(self):
        # 1280x720 的真实画面里，墙上挂画的「肩宽」约 150 像素（画面宽度的 12%），不能被当成训练者；
        # 坐在一米多的训练者肩宽在 220 像素以上
        poster = make_keypoints(hidden=(11, 12), scale=150.0, center=(640.0, 360.0))
        self.assertEqual(PoseProcessor(AppConfig().pose).process(poster, 0.0, 720.0, image_width=1280.0).reason,
                         PoseReason.TOO_FAR_OR_TURNED)
        trainee = make_keypoints(hidden=(11, 12), scale=220.0, center=(640.0, 400.0))
        self.assertTrue(PoseProcessor(AppConfig().pose).process(trainee, 0.0, 720.0, image_width=1280.0).valid)

    def test_seated_rejects_person_too_far(self):
        far = PoseProcessor(AppConfig().pose).process(make_keypoints(hidden=(11, 12), scale=20), 0.0, H)
        self.assertEqual(far.reason, PoseReason.TOO_FAR_OR_TURNED)

    def test_require_hips_switch(self):
        strict = replace(AppConfig().pose, require_hips=True)
        pose = PoseProcessor(strict).process(make_keypoints(hidden=(11, 12)), 0.0, H)
        self.assertFalse(pose.valid)
        self.assertEqual(pose.reason, PoseReason.HIP_NOT_VISIBLE)

    def test_hips_are_used_when_visible(self):
        pose = PoseProcessor(AppConfig().pose).process(make_keypoints(), 0.0, H)
        self.assertEqual(pose.frame.axis_source, "hips")
        self.assertAlmostEqual(pose.frame.trunk_length, 1.45 * 60, places=6)
        self.assertIsNotNone(pose.frame.to_dict()["hip_mid"])
        json.dumps(pose.to_dict(), allow_nan=False)

    def test_rejects_turned_body(self):
        processor = PoseProcessor(AppConfig().pose)
        self.assertTrue(processor.process(make_keypoints(yaw_deg=20), 0.0, H).valid)
        self.assertEqual(processor.process(make_keypoints(yaw_deg=70), 1.0, H).reason, PoseReason.TURNED_TOO_FAR)

    def test_rejects_tilted_trunk(self):
        processor = PoseProcessor(AppConfig().pose)
        self.assertTrue(processor.process(make_keypoints(tilt_deg=20), 0.0, H).valid)
        self.assertEqual(processor.process(make_keypoints(tilt_deg=50), 1.0, H).reason, PoseReason.TRUNK_TILTED)

    def test_rejects_person_too_far_away(self):
        far = PoseProcessor(AppConfig().pose).process(make_keypoints(scale=8), 0.0, H)
        self.assertEqual(far.reason, PoseReason.TRUNK_TOO_SHORT)

    def test_turned_person_still_reports_turning(self):
        # 侧身的人肩宽也变窄，但原因要报「侧身」而不是「太远」：两种情况给用户的提示不一样
        processor = PoseProcessor(AppConfig().pose)
        self.assertEqual(processor.process(make_keypoints(yaw_deg=75, scale=120), 0.0, H).reason, PoseReason.TURNED_TOO_FAR)

    def test_json_never_contains_nan(self):
        # 浏览器的 JSON.parse 不认 NaN，无效帧也必须能序列化成合法 JSON
        processor = PoseProcessor(AppConfig().pose)
        for frame in (processor.process(None, 0.0, H), processor.process(make_keypoints(hidden=(11,)), 1.0, H),
                      processor.process(make_keypoints(), 2.0, H)):
            json.dumps(frame.to_dict(), allow_nan=False)


class TestSmoothing(unittest.TestCase):
    def test_restarts_after_a_long_gap(self):
        processor = PoseProcessor(AppConfig().pose)
        processor.process(make_keypoints(center=(320, 240)), 0.0, H)
        # 隔了 2 秒才来下一帧，而且人挪了位置：输出必须等于当前帧，不能和旧位置混在一起
        later = processor.process(make_keypoints(center=(420, 240)), 2.0, H)
        np.testing.assert_allclose(later.local, later.local_raw)

    def test_blends_consecutive_frames(self):
        # 参考帧间隔（1/30 秒）下 alpha 正好是 0.5：两帧的肘部局部坐标应当各占一半
        processor = PoseProcessor(AppConfig().pose)
        processor.process(make_keypoints(left_arm=(10, 170)), 0.0, H)
        second = processor.process(make_keypoints(left_arm=(90, 170)), 1 / 30, H)
        self.assertAlmostEqual(second.local[7, 1], 0.5 * math.cos(math.radians(10.0)), places=5)

    def test_smoothing_is_frame_rate_independent(self):
        # 同一段动作分别用 120fps 和 15fps 采样：平滑后的抬举角在相同时刻应当接近，也就是滞后时间和帧率无关
        motion = Trajectory([(0.0, 10.0), (0.5, 10.0), (1.5, 90.0), (2.0, 90.0)])
        fast = {round(f.timestamp, 4): f.left.raise_angle for f in run_features(make_sequence(frame_times(2.0, 120), motion))}
        slow = [(round(f.timestamp, 4), f.left.raise_angle) for f in run_features(make_sequence(frame_times(2.0, 15), motion))]
        diffs = [abs(angle - fast[t]) for t, angle in slow if t in fast and 0.6 < t < 1.4]
        self.assertGreater(len(diffs), 5)
        self.assertLess(max(diffs), 6.0)

    def test_velocity_gap_after_invalid_frame(self):
        # 中间一帧没检测到人：之后的第一帧不算速度，再往后恢复
        frames = []
        for i, (t, kps) in enumerate(make_sequence(frame_times(1.0), linear(10, 60))):
            frames.append((t, None if i == 15 else kps))
        result = run_features(frames)
        self.assertFalse(result[15].pose_valid)
        self.assertTrue(math.isnan(result[16].left.raise_velocity))
        self.assertFalse(math.isnan(result[17].left.raise_velocity))
        self.assertAlmostEqual(result[17].left.raise_velocity, 60.0, delta=1.0)

    def test_velocity_with_irregular_frames_and_drops(self):
        # 60°/s 匀速抬举：帧间隔抖动、随机丢帧时测到的角速度仍然要接近 60
        for label, times in (("30fps", frame_times(2.5, 30.0)), ("irregular", irregular_times(2.5, 30.0, 0.5, 0.15, seed=1))):
            with self.subTest(label):
                frames = [f for f in run_features(make_sequence(times, linear(20, 60))) if 0.5 < f.timestamp < 2.0]
                velocities = [f.left.raise_velocity for f in frames]
                self.assertGreater(len(velocities), 5)
                self.assertFalse(any(math.isnan(v) for v in velocities))
                self.assertLess(max(abs(v - 60.0) for v in velocities), 1.0)

    def test_gap_too_long_for_velocity(self):
        processor = PoseProcessor(AppConfig().pose)
        extractor = FeatureExtractor(AppConfig())
        extractor.update(processor.process(make_keypoints(left_arm=(10, 170)), 0.0, H))
        features = extractor.update(processor.process(make_keypoints(left_arm=(60, 170)), 0.5, H))
        self.assertTrue(math.isnan(features.left.raise_velocity))  # 停顿之后的第一帧不能算出一个巨大的速度
        self.assertAlmostEqual(features.left.raise_angle, 60.0, places=6)

    def test_helpers(self):
        self.assertAlmostEqual(wrap180(350.0), -10.0)
        self.assertAlmostEqual(wrap180(-190.0), 170.0)
        ema = ScalarEma(0.5, 1 / 30)
        ema.update(10.0, 1 / 30)
        self.assertTrue(math.isnan(ema.update(math.nan, 1 / 30)))
        self.assertEqual(ema.update(50.0, 1 / 30), 50.0)  # 重新从当前值起步

    def test_scalar_ema_time_constant(self):
        # 同一条斜坡用两种帧率采样：滞后换算成时间都应当等于时间常数（这里 1/30 秒）
        def lag_ms(dt):
            ema = ScalarEma(0.5, 1 / 30)
            for i in range(1, 400):
                value = ema.update(100.0 * i * dt, dt)
            return (100.0 * 399 * dt - value) / 100.0 * 1000.0

        self.assertAlmostEqual(lag_ms(1 / 120), 1000.0 / 30, delta=0.5)
        self.assertAlmostEqual(lag_ms(1 / 15), 1000.0 / 30, delta=0.5)


class TestFeatures(unittest.TestCase):
    def test_straight_arm(self):
        f = single_frame(left_arm=(90, 180), right_arm=(90, 180))
        self.assertAlmostEqual(f.left.elbow_angle, 180.0, delta=1e-3)
        self.assertAlmostEqual(f.left.raise_angle, 90.0, places=4)
        self.assertAlmostEqual(f.left.wrist_height, 0.0, places=6)
        self.assertAlmostEqual(f.left.wrist_outward, UPPER_ARM + FOREARM, places=6)
        self.assertAlmostEqual(f.left.upper_arm_ratio, UPPER_ARM, places=6)

    def test_bent_elbow_angle(self):
        f = single_frame(left_arm=(90, 90), right_arm=(90, 90))
        self.assertAlmostEqual(f.left.elbow_angle, 90.0, places=4)

    def test_raise_angle_matches_pose(self):
        for raise_deg in (0.0, 45.0, 90.0, 120.0, 170.0):
            with self.subTest(raise_deg):
                f = single_frame(left_arm=(raise_deg, 160), right_arm=(raise_deg, 160))
                self.assertAlmostEqual(f.left.raise_angle, raise_deg, places=4)
                self.assertAlmostEqual(f.right.raise_angle, raise_deg, places=4)
                self.assertAlmostEqual(f.left.elevation_angle, raise_deg, places=4)

    def test_inward_arm_is_negative(self):
        # 右臂横过身体、指向解剖左（画面右侧）：抬举角为负，说明它在往身体内侧走，不是外展
        kps = make_keypoints()
        kps[8] = kps[6] + np.array([60.0, 0.0, 0.95])
        pose = PoseProcessor(AppConfig().pose).process(kps, 0.0, H)
        f = FeatureExtractor(AppConfig()).update(pose)
        self.assertAlmostEqual(f.right.raise_angle, -90.0, places=4)
        self.assertAlmostEqual(f.right.elevation_angle, 90.0, places=4)  # 不分内外的夹角分不出这个区别

    def test_hanging_arm(self):
        f = single_frame(left_arm=(0, 180), right_arm=(0, 180))
        self.assertAlmostEqual(f.left.wrist_height, -(UPPER_ARM + FOREARM), places=6)
        self.assertAlmostEqual(f.left.wrist_outward, 0.0, places=6)

    def test_outward_is_positive_for_both_sides(self):
        f = single_frame(left_arm=(60, 170), right_arm=(60, 170))
        self.assertGreater(f.left.wrist_outward, 0.0)
        self.assertGreater(f.right.wrist_outward, 0.0)
        self.assertAlmostEqual(f.left.wrist_outward, f.right.wrist_outward, places=6)

    def test_wrist_outward_is_measured_from_own_shoulder(self):
        f = single_frame(left_arm=(90, 170), right_arm=(90, 170))
        expected = UPPER_ARM + FOREARM * math.sin(math.radians(100.0))  # 前臂比上臂多弯 10°
        self.assertAlmostEqual(f.left.wrist_outward, expected, places=4)

    def test_left_comes_from_left_keypoints(self):
        # 只动左臂（关键点 5/7/9）：左臂特征跟着变，右臂的一模不变
        rest = single_frame(left_arm=(10, 170), right_arm=(10, 170))
        lifted = single_frame(left_arm=(90, 170), right_arm=(10, 170))
        self.assertGreater(lifted.left.raise_angle, 85.0)
        self.assertAlmostEqual(lifted.right.raise_angle, rest.right.raise_angle, places=6)
        self.assertAlmostEqual(lifted.left.raise_angle, rest.left.raise_angle + 80.0, places=4)

    def test_foreshortened_upper_arm_rejected(self):
        kps = make_keypoints()
        kps[7] = kps[5] + np.array([3.0, 2.0, 0.95])  # 上臂正对镜头，投影只剩几个像素
        f = FeatureExtractor(AppConfig()).update(PoseProcessor(AppConfig().pose).process(kps, 0.0, H))
        self.assertFalse(f.left.valid)
        self.assertEqual(f.left.reason, FeatureReason.UPPER_ARM_FORESHORTENED)
        self.assertTrue(f.right.valid)

    def test_missing_wrist_or_elbow(self):
        self.assertEqual(single_frame(hidden=(9,)).left.reason, FeatureReason.WRIST_NOT_VISIBLE)
        self.assertEqual(single_frame(hidden=(7,)).left.reason, FeatureReason.ELBOW_NOT_VISIBLE)
        self.assertTrue(single_frame(hidden=(9,)).right.valid)

    def test_head_top_estimate(self):
        self.assertAlmostEqual(single_frame().head_top_height, 0.53 + 0.45, places=4)
        self.assertIsNone(single_frame(hidden=(0, 3, 4)).head_top_height)

    def test_forearm_foreshortened_disables_elbow_angle(self):
        kps = make_keypoints(left_arm=(90, 120))
        kps[9] = kps[7] + np.array([4.0, 0.0, 0.95])  # 前臂指向镜头：肘角不可信，但抬举角仍然可用
        f = FeatureExtractor(AppConfig()).update(PoseProcessor(AppConfig().pose).process(kps, 0.0, H))
        self.assertTrue(f.left.valid)
        self.assertFalse(f.left.elbow_valid)
        self.assertTrue(math.isnan(f.left.elbow_angle))
        self.assertAlmostEqual(f.left.raise_angle, 90.0, places=4)

    def test_invalid_pose_gives_invalid_features(self):
        f = FeatureExtractor(AppConfig()).update(PoseProcessor(AppConfig().pose).process(None, 0.0, H))
        self.assertFalse(f.pose_valid)
        self.assertFalse(f.left.valid)
        self.assertEqual(f.left.reason, FeatureReason.POSE_INVALID)
        self.assertIsNone(f.head_top_height)
        json.dumps(f.left.to_dict(), allow_nan=False)

    def test_velocity_sign_follows_motion(self):
        up = run_features(make_sequence(frame_times(1.0), linear(10, 60)))
        down = run_features(make_sequence(frame_times(1.0), linear(150, -60)))
        self.assertGreater(up[-1].left.raise_velocity, 50.0)
        self.assertLess(down[-1].left.raise_velocity, -50.0)
        self.assertGreater(up[-1].left.wrist_height_velocity, 0.0)
        self.assertLess(down[-1].left.wrist_height_velocity, 0.0)

    def test_wrist_height_velocity_is_per_second(self):
        # 抬举角以 60 度/秒匀速上升：测到的手腕高度速度（肩宽/秒）要等于解析导数，而不是「每帧变化量」。
        # 坐标平滑 + 速度平滑带来约 0.1 秒的固定滞后，所以拿 0.1 秒前的解析值来比
        lag, samples = 0.1, []
        for f in run_features(make_sequence(frame_times(1.0), linear(20, 60))):
            if not f.left.valid or math.isnan(f.left.wrist_height_velocity) or not 0.3 < f.timestamp < 0.7:
                continue
            theta = math.radians(20.0 + 60.0 * (f.timestamp - lag))
            expected = (math.sin(theta) + FOREARM * math.sin(theta + math.radians(10.0))) * math.radians(60.0)
            samples.append((f.left.wrist_height_velocity, expected))
        self.assertGreater(len(samples), 5)
        for measured, expected in samples:
            self.assertAlmostEqual(measured, expected, delta=0.06)


class TestSubjectTracker(unittest.TestCase):
    @staticmethod
    def det():
        return PersonDetection(np.zeros((17, 3)), 0.9, (100, 100, 400, 470))

    def test_id_stays_while_present_and_increments_after_leaving(self):
        tracker = SubjectTracker()
        self.assertEqual(tracker.update([self.det()])[1], 1)
        self.assertEqual(tracker.update([self.det()])[1], 1)
        self.assertEqual(tracker.update([]), (None, 1))  # 离开画面：没有主体，ID 保留
        self.assertEqual(tracker.update([]), (None, 1))
        self.assertEqual(tracker.update([self.det()])[1], 2)  # 回来：算新的一次出现
        tracker.reset()
        self.assertEqual(tracker.update([self.det()])[1], 3)

    def test_takes_the_largest_box_whichever_is_listed_first(self):
        # 模型按置信度从高到低输出，这里不分先后：选的是框最大的那个（离镜头最近的人）。
        # 更细的规则（跟住同一个人、背景人物照片不抢位）见 test_subject_lock.py
        big = self.det()
        small = PersonDetection(np.zeros((17, 3)), 0.95, (0, 0, 10, 10))
        subject, _ = SubjectTracker().update([small, big])
        self.assertIs(subject, big)


if __name__ == "__main__":
    unittest.main()
