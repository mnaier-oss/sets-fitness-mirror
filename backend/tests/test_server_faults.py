"""故障隔离：一帧处理出错、一条消息序列化失败时，会话不能变成「连接还在、但永远不再工作」。

不需要摄像头，也不加载真实模型。对应外部代码审查的发现：
- H1 推理线程没有异常隔离
- M2 发送任务和指标任务会被一条坏消息结束
- L1 重复的 infer 定义让「模型未加载」的保护失效
外加一条计数契约：计过一次的那一回，下一帧不能再计一次。
"""
from __future__ import annotations

import asyncio
import json
import unittest

import numpy as np

from config import AppConfig
from exercise_manager import ExerciseManager
from pipeline import PosePipeline
from pose_processor import PoseEstimator
from tests.synthetic import frame_times, make_sequence
from tests.test_lateral_raise import symmetric
from tests.test_server_parts import FakeModel, Harness

FATAL_AFTER = 5  # 连续多少帧处理出错算致命


def body_sequence(frames):
    """会话里用的关键点要落在测试图像（480×640）的像素坐标里。"""
    return make_sequence(frames, *symmetric(0)[:2], scale=120.0)


def rep_sequence(count: int):
    left, right, duration = symmetric(count)
    return make_sequence(frame_times(duration, 30.0), left, right, scale=120.0)[::2]  # 15 帧 / 秒


async def feed_tolerant(h: Harness, capture_ts: float, keypoints) -> bool:
    """送一帧并等它有结果。处理成功返回 True；处理出错（后端报了 internal_error）返回 False。"""
    before = h.session.metrics()["processed_frames"]
    errors = len(h.errors())
    h.model.set_next(keypoints)
    h.submit(h.next_frame_id, capture_ts)
    h.next_frame_id += 1
    await h._until(lambda: h.session.metrics()["processed_frames"] > before or len(h.errors()) > errors)
    return h.session.metrics()["processed_frames"] == before + 1


class TestEstimatorGuard(unittest.TestCase):
    def test_infer_before_load_reports_a_clear_runtime_error(self):
        estimator = PoseEstimator(AppConfig().pose, load=False)
        with self.assertRaisesRegex(RuntimeError, "加载"):
            estimator.infer(np.zeros((480, 640, 3), np.uint8))


class TestWorkerFaultIsolation(unittest.IsolatedAsyncioTestCase):
    async def test_worker_survives_an_exception_in_the_pipeline(self):
        async with Harness(FakeModel()) as h:
            # 计数状态下才是全速处理（没开始训练时探测帧有限频），所以先开始计数
            started = await h.command({"type": "start_counting", "request_id": "s", "exercise": "lateral_raise"})
            self.assertTrue(started["ok"])
            rest = body_sequence(frame_times(1.0))
            await h.feed(rest[0][0], rest[0][1])
            await h.feed(rest[1][0], rest[1][1])

            original = h.session._pipeline.process

            def broken(*args, **kwargs):
                raise ValueError("boom")

            h.session._pipeline.process = broken
            self.assertFalse(await feed_tolerant(h, rest[2][0], rest[2][1]))
            error = h.of_type("error")[-1]
            self.assertEqual(error["code"], "internal_error")
            self.assertFalse(error["fatal"])

            h.session._pipeline.process = original  # 故障消失后，同一个会话要能继续工作
            await h.feed(rest[3][0], rest[3][1])
            await h.feed(rest[4][0], rest[4][1])
            self.assertFalse(h.session.closed)
            ack = await h.command({"type": "pause_counting", "request_id": "r1"})
            self.assertTrue(ack["ok"])
            self.assertEqual(h.session.metrics()["processed_frames"], 4)
            self.assertEqual(len(h.errors()), 1)

    async def test_failure_mid_rep_keeps_confirmed_reps(self):
        """一帧出错不能抹掉已经确认的次数，也不能让做到一半出错的那一下之后被错误地计数。"""
        async with Harness(FakeModel()) as h:
            started = await h.command({"type": "start_counting", "request_id": "s", "exercise": "lateral_raise"})
            self.assertTrue(started["ok"])
            sequence = rep_sequence(2)
            second_rep_rising = 4.5 + 1.0  # 第二次动作从 4.5 秒开始抬起，这时已经离底、还没到顶
            fail_at = next(ts for ts, _ in sequence if ts >= second_rep_rising)
            original = h.session._pipeline.process

            def broken_once(detections, timestamp, image_height, image_width=None):
                if timestamp == fail_at:
                    raise ValueError("boom")
                return original(detections, timestamp, image_height, image_width)

            h.session._pipeline.process = broken_once
            failures = 0
            for ts, keypoints in sequence:
                if not await feed_tolerant(h, ts, keypoints):
                    failures += 1
                    h.session._pipeline.process = original
            self.assertEqual(failures, 1)
            self.assertEqual(len(h.of_type("rep_completed")), 1)  # 第一次有效；做到一半出错的那次作废

            await h.feed_sequence(rep_sequence(1), step=1, t_offset=10.0)
            self.assertEqual(len(h.of_type("rep_completed")), 2)
            ended = await h.command({"type": "end_training", "request_id": "e"})
            self.assertEqual(ended["rep_count"], 2)

    async def test_consecutive_failures_enter_a_fatal_state(self):
        async with Harness(FakeModel()) as h:
            rest = body_sequence(frame_times(1.0))
            await h.feed(rest[0][0], rest[0][1])
            started = await h.command({"type": "start_counting", "request_id": "s", "exercise": "lateral_raise"})
            self.assertTrue(started["ok"])

            original = h.session._pipeline.process
            calls = {"n": 0}

            def always_broken(*args, **kwargs):
                calls["n"] += 1
                raise ValueError("boom")

            h.session._pipeline.process = always_broken
            for i in range(FATAL_AFTER):
                h.model.set_next(rest[0][1])
                h.submit(h.next_frame_id, 5.0 + i * 0.066)
                h.next_frame_id += 1
                await h._until(lambda: calls["n"] == i + 1)
            await h._wait_for(lambda m: m.get("fatal"))  # 致命错误必须送达，不受限频影响
            fatal = [m for m in h.of_type("error") if m.get("fatal")]
            self.assertEqual(len(fatal), 1)

            # 致命之后：就算故障自己好了，这个会话也不再处理帧，命令被明确拒绝
            h.session._pipeline.process = original
            processed = h.session.metrics()["processed_frames"]
            for i in range(2):
                h.model.set_next(rest[0][1])
                h.submit(h.next_frame_id, 6.0 + i * 0.066)
                h.next_frame_id += 1
            await asyncio.sleep(0.15)
            self.assertEqual(calls["n"], FATAL_AFTER)
            self.assertEqual(h.session.metrics()["processed_frames"], processed)

            h.session.submit_command(json.dumps({"type": "resume_counting", "request_id": "r"}))
            reply = await h._wait_for(lambda m: m.get("request_id") == "r")
            self.assertEqual(reply["type"], "error")
            self.assertTrue(reply["fatal"])


class TestSenderIsolation(unittest.IsolatedAsyncioTestCase):
    async def test_sender_survives_an_unserialisable_message(self):
        async with Harness(FakeModel()) as h:
            h.session._enqueue({"type": "pose_update", "frame_id": 1, "value": float("nan")})
            pose = await h._wait_for(lambda m: m["type"] == "pose_update")
            self.assertIsNone(pose["value"])  # NaN 输出成 null，不能让 JSON 序列化失败

            h.session._enqueue({"type": "rep_completed", "event_id": "e1", "rep_count": 1})
            rep = await h._wait_for(lambda m: m["type"] == "rep_completed")
            self.assertEqual(rep["event_id"], "e1")

    async def test_metrics_loop_survives_a_bad_tick(self):
        async with Harness(FakeModel()) as h:
            rest = body_sequence(frame_times(1.0))
            await h.feed(rest[0][0], rest[0][1])
            started = await h.command({"type": "start_counting", "request_id": "s", "exercise": "lateral_raise"})
            self.assertTrue(started["ok"])

            original = h.session.metrics
            calls = {"n": 0}

            def broken_once():
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("boom")
                return original()

            h.session.metrics = broken_once
            task = asyncio.create_task(h.session.metrics_loop(interval=0.01))
            try:
                await h._wait_for(lambda m: m["type"] == "metrics")
                self.assertGreater(calls["n"], 1)
            finally:
                task.cancel()


class TestCountContract(unittest.TestCase):
    def test_a_counted_rep_is_not_counted_again_on_the_next_frame(self):
        """协调器计过一次之后，识别器必须真的解锁两臂：同样的姿势再来几帧也不能再计。"""
        config = AppConfig()
        pipeline = PosePipeline(config)
        manager = ExerciseManager(config)
        manager.start_exercise("lateral_raise")
        events = []
        for ts, keypoints in rep_sequence(1):
            events += manager.process(pipeline.process_keypoints(keypoints, ts, 480.0).features)
        self.assertEqual(len(events), 1)
        ts, keypoints = rep_sequence(1)[-1]
        for i in range(1, 4):
            later = manager.process(pipeline.process_keypoints(keypoints, ts + i * 0.066, 480.0).features)
            self.assertEqual(later, [])
        self.assertEqual(manager.state()["rep_count"], 1)


if __name__ == "__main__":
    unittest.main()
