"""主体锁定：画面里有背景人物照片、挂画时，训练者不会被顶掉。外加诊断日志的行为。"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import diagnostics
from config import AppConfig
from diagnostics import TraceRecorder
from pipeline import PosePipeline
from pose_processor import PersonDetection, SubjectTracker
from tests.synthetic import make_keypoints
from tests.test_server_parts import FakeModel, Harness

USER = (100.0, 60.0, 540.0, 470.0)        # 训练者：离镜头近，框大
PORTRAIT = (260.0, 20.0, 380.0, 190.0)    # 背景墙上的人物挂画：框小，紧挨着人的头肩
USER_KEYPOINTS = make_keypoints(center=(320.0, 240.0), scale=90.0)
PICTURE_KEYPOINTS = make_keypoints(center=(600.0, 60.0), scale=12.0)


def person(box, confidence=0.9) -> PersonDetection:
    return PersonDetection(np.zeros((17, 3)), confidence, box)


class TestSubjectLock(unittest.TestCase):
    def test_largest_box_wins_whatever_the_confidence_order(self):
        # 模型按置信度从高到低输出：挂画排第一也不会被选中，选的是框最大的训练者
        user, portrait = person(USER, 0.6), person(PORTRAIT, 0.95)
        subject, subject_id = SubjectTracker().update([portrait, user])
        self.assertIs(subject, user)
        self.assertEqual(subject_id, 1)

    def test_stays_on_the_person_while_the_portrait_scores_higher(self):
        tracker = SubjectTracker()
        tracker.update([person(USER)], 0.0)
        for n in range(1, 40):
            subject, subject_id = tracker.update([person(PORTRAIT, 0.95), person(USER, 0.6)], n * 0.066)
            self.assertEqual((subject.bbox, subject_id), (USER, 1))

    def test_a_dropped_frame_does_not_switch_to_the_portrait(self):
        tracker = SubjectTracker()
        tracker.update([person(USER)], 0.0)
        self.assertEqual(tracker.update([person(PORTRAIT, 0.95)], 0.066), (None, 1))  # 这一帧没看到人：按「没人」处理
        self.assertEqual(tracker.update([person(PORTRAIT, 0.95)], 0.5), (None, 1))
        subject, subject_id = tracker.update([person(PORTRAIT, 0.95), person(USER, 0.6)], 0.6)  # 人回来了：还是同一个人
        self.assertEqual((subject.bbox, subject_id), (USER, 1))

    def test_gives_up_after_the_hold_and_picks_the_largest_remaining(self):
        tracker = SubjectTracker()
        tracker.update([person(USER)], 0.0)
        self.assertEqual(tracker.update([person(PORTRAIT)], 0.5), (None, 1))    # 从跟丢那一刻起空等
        self.assertEqual(tracker.update([person(PORTRAIT)], 1.49), (None, 1))   # 还没等满
        subject, subject_id = tracker.update([person(PORTRAIT)], 1.5)           # 人真的走了：重新选人
        self.assertEqual((subject.bbox, subject_id), (PORTRAIT, 2))

    def test_box_that_shrank_a_lot_is_not_the_same_person(self):
        # 位置重叠但面积只剩四分之一：更像是另一个更远的人或照片，不接着跟
        tracker = SubjectTracker()
        tracker.update([person(USER)], 0.0)
        self.assertEqual(tracker.update([person((220.0, 180.0, 420.0, 330.0))], 0.066), (None, 1))

    def test_reset_releases_the_lock(self):
        tracker = SubjectTracker()
        tracker.update([person(USER)], 0.0)
        tracker.reset()
        subject, subject_id = tracker.update([person(PORTRAIT)], 0.066)
        self.assertEqual((subject.bbox, subject_id), (PORTRAIT, 2))

    def test_without_a_timestamp_it_picks_again_immediately(self):
        tracker = SubjectTracker()
        tracker.update([person(USER)])
        subject, subject_id = tracker.update([person(PORTRAIT)])
        self.assertEqual((subject.bbox, subject_id), (PORTRAIT, 2))

    def test_a_person_moving_between_frames_is_still_followed(self):
        tracker = SubjectTracker()
        tracker.update([person(USER)], 0.0)
        boxes = [(90.0, 70.0, 520.0, 460.0), (120.0, 40.0, 560.0, 475.0), (150.0, 60.0, 580.0, 460.0)]
        for n, box in enumerate(boxes, 1):
            subject, _ = tracker.update([person(box, 0.7)], n * 0.066)
            self.assertEqual(subject.bbox, box)


class TestPipelineUsesTheLockedPerson(unittest.TestCase):
    def test_pose_comes_from_the_person_not_the_picture(self):
        detections = [PersonDetection(PICTURE_KEYPOINTS, 0.95, PORTRAIT), PersonDetection(USER_KEYPOINTS, 0.6, USER)]
        first = PosePipeline(AppConfig()).process(detections, 0.0, 480.0)
        self.assertTrue(first.pose_valid)
        self.assertEqual(first.subject_id, 1)
        np.testing.assert_allclose(first.pose.keypoints_px, USER_KEYPOINTS[:, :2])


class TestSessionDiagnostics(unittest.IsolatedAsyncioTestCase):
    async def test_pose_update_says_how_many_people_were_found(self):
        async with Harness(FakeModel()) as h:
            await h.command({"type": "select_exercise", "exercise": "lateral_raise", "request_id": "c1"})
            await h.command({"type": "start_counting", "exercise": "lateral_raise", "request_id": "c2"})
            await h.feed(1.0, USER_KEYPOINTS)
            await h._wait_for(lambda m: m["type"] == "pose_update" and m.get("persons") == 1)
            await h.feed(1.066, None)
            await h._wait_for(lambda m: m["type"] == "pose_update" and m.get("persons") == 0)
            persons = [m["persons"] for m in h.sent if m["type"] == "pose_update"]
            self.assertEqual(persons, [1, 0])

    async def test_trace_file_has_header_commands_and_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = TraceRecorder("abc123", enabled=True, directory=Path(tmp))
            async with Harness(FakeModel(), trace=recorder) as h:
                await h.command({"type": "select_exercise", "exercise": "lateral_raise", "request_id": "c1"})
                await h.command({"type": "start_counting", "exercise": "lateral_raise", "request_id": "c2"})
                await h.feed(1.0, USER_KEYPOINTS)
                text = recorder.path.read_text(encoding="utf-8")
        lines = [json.loads(line) for line in text.splitlines()]
        kinds = [line["type"] for line in lines]
        self.assertEqual(kinds[0], "session")
        self.assertEqual(kinds.count("command"), 2)
        self.assertEqual(kinds[-1], "frame")
        frame = lines[-1]
        self.assertEqual((frame["frame_id"], frame["state"]), (1, "COUNTING"))
        self.assertEqual((len(frame["detections"]), frame["detections"][0][0], frame["selected"]), (1, 0.9, 0))
        self.assertEqual(frame["pose"]["reason"], "OK")
        self.assertEqual(len(frame["keypoints"]), 17)
        self.assertIn("max_det", lines[0]["model"])
        self.assertNotIn("NaN", text)  # 缺失的数值写成 null，文件始终是合法 JSON

    async def test_broken_recorder_never_affects_the_session(self):
        class Exploding:
            def write(self, record):
                raise OSError("disk full")

            def close(self):
                raise RuntimeError("boom")

        async with Harness(FakeModel(), trace=Exploding()) as h:
            await h.command({"type": "select_exercise", "exercise": "lateral_raise", "request_id": "c1"})
            await h.command({"type": "start_counting", "exercise": "lateral_raise", "request_id": "c2"})
            await h.feed(1.0, USER_KEYPOINTS)
            self.assertEqual(h.session.metrics()["processed_frames"], 1)
            self.assertEqual(len(h.errors()), 0)
            await h._wait_for(lambda m: m["type"] == "pose_update")  # 诊断坏掉了，识别结果照常发出

    def test_disabled_by_flag_or_by_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            recorder = TraceRecorder("x", enabled=False, directory=directory)
            recorder.write({"type": "frame"})
            self.assertIsNone(recorder.path)
            old = os.environ.get("MIRROR_TRACE")
            os.environ["MIRROR_TRACE"] = "0"
            try:
                self.assertFalse(TraceRecorder("y", directory=directory).enabled)
            finally:
                if old is None:
                    os.environ.pop("MIRROR_TRACE", None)
                else:
                    os.environ["MIRROR_TRACE"] = old
            self.assertEqual(list(directory.iterdir()), [])

    def test_stops_after_the_line_limit_and_keeps_only_recent_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            recorder = TraceRecorder("z", enabled=True, directory=directory)
            old_limit, old_files = diagnostics.MAX_LINES, diagnostics.MAX_FILES
            diagnostics.MAX_LINES, diagnostics.MAX_FILES = 3, 2
            try:
                for n in range(10):
                    recorder.write({"type": "frame", "n": n})
                self.assertFalse(recorder.enabled)
                self.assertEqual(len(recorder.path.read_text(encoding="utf-8").splitlines()), 3)
                for n in range(4):
                    TraceRecorder(f"s{n}", enabled=True, directory=directory).close()
                self.assertEqual(len(list(directory.glob("trace_*.jsonl"))), 2)
            finally:
                diagnostics.MAX_LINES, diagnostics.MAX_FILES = old_limit, old_files

    def test_deletes_logs_older_than_the_keep_days(self):
        # 用过的数据不长期留着：每次新建日志时删掉过了保留期的，保留期内的不动
        def stamp(days):
            return time.strftime("%Y%m%d", time.localtime(time.time() - days * 86400))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            old_days = diagnostics.KEEP_DAYS
            diagnostics.KEEP_DAYS = 7
            try:
                for name in (f"trace_{stamp(3)}_recent.jsonl", f"trace_{stamp(30)}_old.jsonl"):
                    (directory / name).write_text("", encoding="utf-8")
                recorder = TraceRecorder("new", enabled=True, directory=directory)
                recorder.close()
                self.assertEqual([path.name for path in sorted(directory.glob("trace_*.jsonl"))],
                                 [f"trace_{stamp(3)}_recent.jsonl", recorder.path.name])
            finally:
                diagnostics.KEEP_DAYS = old_days


if __name__ == "__main__":
    unittest.main()
