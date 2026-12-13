"""服务层的合成测试：帧协议、模型生命周期、会话状态保护。不需要摄像头，也不加载真实模型。

真实模型 + 真实 WebSocket 的端到端测试在 test_server_live.py。
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import unittest

import cv2
import numpy as np

from config import AppConfig
from diagnostics import TraceRecorder
from frame_protocol import (HEADER_SIZE, PROTOCOL_VERSION, FrameProtocolError, FrameSequence, decode_frame,
                            encode_frame)
from model_service import ModelState, PoseModelService, timing_stats
from pose_processor import PersonDetection
from tests.synthetic import frame_times, make_sequence
from tests.test_lateral_raise import symmetric
from ws_session import TrainingState, MirrorSession

BLANK_JPEG = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
BAD_JPEG = b"\xff\xd8broken"


def box_of(keypoints: np.ndarray) -> tuple[float, float, float, float]:
    visible = keypoints[:, 2] >= 0.5
    return (float(keypoints[visible, 0].min()), float(keypoints[visible, 1].min()),
            float(keypoints[visible, 0].max()), float(keypoints[visible, 1].max()))


class FakeModel:
    """假模型：不推理，直接返回测试预先放好的一帧关键点。infer() 的调用次数可查。"""

    def __init__(self, infer_seconds: float = 0.002) -> None:
        self._next = None
        self._lock = threading.Lock()
        self.calls = 0
        self.infer_seconds = infer_seconds

    def set_next(self, keypoints) -> None:
        self._next = keypoints

    def infer(self, image):
        with self._lock:
            self.calls += 1
            keypoints, self._next = self._next, None
        time.sleep(self.infer_seconds)
        detections = [] if keypoints is None else [PersonDetection(keypoints, 0.9, box_of(keypoints))]
        return detections, 2.0


class Harness:
    """把会话跑在真实事件循环里，出站消息收进一个列表。"""

    def __init__(self, model, trace: TraceRecorder | None = None) -> None:
        self.model = model
        self.trace = trace
        self.sent: list[dict] = []
        self.session: MirrorSession | None = None
        self.next_frame_id = 1

    async def __aenter__(self):
        # 默认不往 logs/ 里写；要验证诊断日志的测试可以自己传一个开着的
        self.session = MirrorSession(self.model, AppConfig(), asyncio.get_running_loop(),
                                     trace=self.trace if self.trace is not None
                                     else TraceRecorder("test", enabled=False))
        self.session.start()
        self._sender = asyncio.create_task(self.session.sender(self._send))
        return self

    async def __aexit__(self, *exc) -> None:
        self.session.mark_closed()
        self._sender.cancel()
        self.session.join(2.0)

    async def _send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def command(self, cmd: dict) -> dict:
        self.session.submit_command(json.dumps(cmd))
        return await self._wait_for(lambda m: m["type"] == "ack" and m.get("request_id") == cmd.get("request_id"))

    def submit(self, frame_id: int, capture_ts: float, jpeg: bytes = BLANK_JPEG) -> None:
        self.session.submit_frame(encode_frame(frame_id, capture_ts * 1000.0, jpeg))

    async def feed(self, capture_ts: float, keypoints) -> None:
        """送一帧合法的帧并等它处理完。keypoints 是假模型这一帧要返回的结果。"""
        before = self.session.metrics()["processed_frames"]
        self.model.set_next(keypoints)
        self.submit(self.next_frame_id, capture_ts)
        self.next_frame_id += 1
        await self._until(lambda: self.session.metrics()["processed_frames"] > before)
        if self.session.metrics()["processed_frames"] != before + 1:
            raise AssertionError(f"frame was not processed; errors so far: {self.errors()}")

    async def feed_sequence(self, sequence, step: int = 2, t_offset: float = 0.0) -> None:
        """隔帧送一段动作：时间戳是录制里真实的，相当于 15fps。t_offset 把整段时间往后挪，保证时间戳递增。"""
        for capture_ts, keypoints in sequence[::step]:
            await self.feed(capture_ts + t_offset, keypoints)

    async def _until(self, predicate, timeout: float = 3.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not predicate():
            if loop.time() > deadline:
                raise AssertionError("timed out waiting for the session")
            await asyncio.sleep(0.002)

    async def _wait_for(self, predicate, timeout: float = 3.0) -> dict:
        loop = asyncio.get_running_loop()
        deadline, seen = loop.time() + timeout, 0
        while loop.time() < deadline:
            while seen < len(self.sent):
                message = self.sent[seen]
                seen += 1
                if predicate(message):
                    return message
            await asyncio.sleep(0.002)
        raise AssertionError(f"message not received; got {[m['type'] for m in self.sent]}")

    def of_type(self, kind: str) -> list[dict]:
        return [m for m in self.sent if m["type"] == kind]

    def errors(self) -> list[str]:
        return [m["code"] for m in self.sent if m["type"] == "error"]


class TestFrameProtocol(unittest.TestCase):
    def test_round_trip_big_endian(self):
        packet = encode_frame(0x01020304, 123456.789, b"\xff\xd8abc")
        self.assertEqual(len(packet), HEADER_SIZE + 5)
        self.assertEqual(packet[:1], bytes([PROTOCOL_VERSION]))
        self.assertEqual(packet[1:5], b"\x01\x02\x03\x04")  # 大端序
        decoded = decode_frame(packet)
        self.assertEqual(decoded.frame_id, 0x01020304)
        self.assertAlmostEqual(decoded.capture_ts, 123.456789, places=6)
        self.assertEqual(decoded.jpeg, b"\xff\xd8abc")

    def test_rejects_bad_frames(self):
        jpeg = b"\xff\xd8data"
        bad = {
            "short": b"\x01\x00\x00",
            "version": bytes([9]) + encode_frame(1, 5.0, jpeg)[1:],
            "not_jpeg": encode_frame(1, 5.0, b"PNG!"),
            "nan": encode_frame(1, float("nan"), jpeg),
            "negative": encode_frame(1, -1.0, jpeg),
            "huge": encode_frame(1, 1e20, jpeg),
        }
        for name, data in bad.items():
            with self.subTest(name), self.assertRaises(FrameProtocolError):
                decode_frame(data)
        with self.assertRaises(FrameProtocolError):
            encode_frame(-1, 1.0, jpeg)

    def test_sequence_checks(self):
        sequence = FrameSequence()
        self.assertIsNone(sequence.check(1, 1.0))
        self.assertEqual(sequence.check(1, 1.5), "frame_id_not_increasing")
        self.assertEqual(sequence.check(2, 1.0), "timestamp_not_monotonic")
        self.assertIsNone(sequence.check(2, 1.5))
        self.assertEqual((sequence.repeated_ids, sequence.non_monotonic_ts), (1, 1))
        sequence.reset()
        self.assertIsNone(sequence.check(1, 0.5))


class FakeEstimator:
    def __init__(self, fail: bool = False) -> None:
        self.loaded = False
        self.fail = fail
        self.calls = 0

    def load(self) -> None:
        if self.fail:
            raise RuntimeError("model file is broken")
        time.sleep(0.01)
        self.loaded = True

    device = "cpu"

    def infer(self, image):
        if not self.loaded:
            raise RuntimeError("not loaded")
        self.calls += 1
        return []

    def warmup(self, rounds: int = 3, size=(480, 640)) -> float:
        for _ in range(rounds):
            self.infer(np.zeros((size[0], size[1], 3), np.uint8))
        return rounds * 0.001

    def release(self) -> None:
        self.loaded = False


class TestModelService(unittest.TestCase):
    def test_lifecycle_and_timings(self):
        estimator = FakeEstimator()
        service = PoseModelService(AppConfig(), estimator=estimator)
        self.assertEqual(service.state, ModelState.STARTING)
        self.assertFalse(service.ready)
        with self.assertRaises(RuntimeError):
            service.infer(np.zeros((480, 640, 3), np.uint8))  # 没就绪不许推理
        service.start()
        service.start()  # 重复启动没有副作用：模型只加载一次
        self.assertTrue(service.wait_until_ready(timeout=5.0))
        self.assertEqual(service.state, ModelState.READY)
        _, elapsed_ms = service.infer(np.zeros((480, 640, 3), np.uint8))
        self.assertGreaterEqual(elapsed_ms, 0.0)
        self.assertEqual(service.state, ModelState.RUNNING)
        snapshot = service.snapshot()
        self.assertTrue(snapshot["ready"])
        timings = snapshot["timings"]
        for key in ("model_load_ms", "first_inference_ms", "warmup_ms", "steady_inference_ms"):
            self.assertIsNotNone(timings[key], key)
        self.assertEqual(timings["device"], "cpu")
        self.assertEqual(estimator.calls, 1 + 3 + 10 + 1)  # 首次推理 + 预热 3 轮 + 稳态 10 次 + 刚才那次
        service.release()
        self.assertEqual(service.state, ModelState.STOPPED)
        self.assertFalse(estimator.loaded)

    def test_load_failure_is_reported_not_hidden(self):
        service = PoseModelService(AppConfig(), estimator=FakeEstimator(fail=True))
        with self.assertLogs("mirror.model", level="ERROR"):  # 失败会被写进日志
            service.start()
            self.assertFalse(service.wait_until_ready(timeout=5.0))
        snapshot = service.snapshot()
        self.assertEqual(snapshot["state"], ModelState.ERROR.value)
        self.assertFalse(snapshot["ready"])
        self.assertIn("model file is broken", snapshot["error"])

    def test_inference_is_serialized(self):
        estimator = FakeEstimator()
        service = PoseModelService(AppConfig(), estimator=estimator)
        service.start()
        self.assertTrue(service.wait_until_ready(timeout=5.0))

        def hammer():
            for _ in range(20):
                service.infer(np.zeros((480, 640, 3), np.uint8))

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(service.snapshot()["timings"]["inference_count"], 80)  # 预热阶段的推理不算正式推理

    def test_timing_stats(self):
        self.assertEqual(timing_stats([]), {"n": 0, "p50": None, "p95": None, "mean": None, "max": None})
        stats = timing_stats(range(1, 101))
        self.assertEqual((stats["n"], stats["p50"], stats["max"]), (100, 50.5, 100.0))


class TestMirrorSession(unittest.IsolatedAsyncioTestCase):
    async def test_full_flow_with_state_protection(self):
        model = FakeModel()
        left, right, duration = symmetric(1)
        rep_sequence = make_sequence(frame_times(duration, 30.0), left, right, scale=120.0)
        async with Harness(model) as harness:
            session = harness.session
            self.assertEqual(session.state, TrainingState.MIRROR_OPEN)

            # 未开始训练：探测帧只用来报告姿态，不运行动作状态机，更不会计数
            for capture_ts in (0.5, 1.0, 1.5):
                await harness.feed(capture_ts, rep_sequence[30][1])
                await asyncio.sleep(0.42)  # 探测帧最多每 0.4 秒处理一帧
            updates = harness.of_type("pose_update")
            self.assertGreaterEqual(len(updates), 2)
            self.assertTrue(all(u["exercise"] is None for u in updates))
            self.assertEqual(harness.of_type("rep_completed"), [])

            # 没选动作不能开始
            ack = await harness.command({"type": "start_counting", "request_id": "r0"})
            self.assertFalse(ack["ok"])
            self.assertEqual(ack["error"], "no_exercise_selected")

            ack = await harness.command({"type": "select_exercise", "exercise": "lateral_raise", "request_id": "r1"})
            self.assertTrue(ack["ok"])
            self.assertEqual(ack["state"], "MIRROR_OPEN")

            # 重复的开始：第一次生效，第二次被忽略，不会启动两套计数
            ack = await harness.command({"type": "start_counting", "request_id": "r2"})
            self.assertTrue(ack["ok"])
            self.assertEqual((ack["state"], ack["rep_count"]), ("COUNTING", 0))
            ack = await harness.command({"type": "start_counting", "request_id": "r3"})
            self.assertTrue(ack["ok"] and ack["ignored"])
            self.assertEqual(ack["state"], "COUNTING")

            # 训练中不能换动作
            ack = await harness.command({"type": "select_exercise", "exercise": "shoulder_press", "request_id": "r4"})
            self.assertFalse(ack["ok"])
            self.assertEqual(ack["error"], "not_allowed_while_counting")

            # 一次完整的侧平举 → 一次计数事件
            await harness.feed_sequence(rep_sequence, t_offset=10.0)
            events = harness.of_type("rep_completed")
            self.assertEqual([e["rep_count"] for e in events], [1])
            self.assertEqual(events[0]["exercise"], "lateral_raise")
            self.assertTrue(events[0]["event_id"])
            updates = [u for u in harness.of_type("pose_update") if u["exercise"] is not None]
            self.assertGreater(len(updates), 50)
            self.assertTrue(all(0.0 <= u["infer_ms"] for u in updates))

            # 暂停：不处理帧、不计数
            ack = await harness.command({"type": "pause_counting", "request_id": "r5"})
            self.assertTrue(ack["ok"])
            self.assertEqual((ack["state"], ack["rep_count"]), ("PAUSED", 1))
            processed = session.metrics()["processed_frames"]
            for capture_ts, keypoints in rep_sequence[::2]:
                harness.model.set_next(keypoints)
                harness.submit(harness.next_frame_id, capture_ts + 20.0)
                harness.next_frame_id += 1
            await asyncio.sleep(0.15)
            self.assertEqual(session.metrics()["processed_frames"], processed)
            self.assertEqual(len(harness.of_type("rep_completed")), 1)
            self.assertGreater(session.metrics()["ignored_frames"], 0)

            # 状态保护：暂停时再暂停、没暂停就继续，都只是被忽略
            self.assertTrue((await harness.command({"type": "pause_counting", "request_id": "r6"}))["ignored"])
            ack = await harness.command({"type": "resume_counting", "request_id": "r7"})
            self.assertTrue(ack["ok"])
            self.assertEqual((ack["state"], ack["rep_count"]), ("COUNTING", 1))
            self.assertTrue((await harness.command({"type": "resume_counting", "request_id": "r7b"}))["ignored"])

            # 继续后计数接着上一次；暂停前做到一半的动作不会在恢复后突然算一次
            await harness.feed_sequence(rep_sequence, t_offset=30.0)
            self.assertEqual([e["rep_count"] for e in harness.of_type("rep_completed")], [1, 2])
            self.assertEqual(len({e["event_id"] for e in harness.of_type("rep_completed")}), 2)

            # 结束：返回统计，之后不能再计数
            ack = await harness.command({"type": "end_training", "request_id": "r8"})
            self.assertTrue(ack["ok"])
            self.assertEqual((ack["state"], ack["rep_count"]), ("TRAINING_ENDED", 2))
            summary = await harness._wait_for(lambda m: m["type"] == "session_summary")
            self.assertEqual((summary["rep_count"], summary["exercise"], len(summary["reps"])), (2, "lateral_raise", 2))
            self.assertTrue((await harness.command({"type": "end_training", "request_id": "r9"}))["ignored"])
            processed = session.metrics()["processed_frames"]
            harness.model.set_next(rep_sequence[30][1])
            harness.submit(harness.next_frame_id, 50.0)
            await asyncio.sleep(0.15)
            self.assertEqual(session.metrics()["processed_frames"], processed)
            self.assertEqual(len(harness.of_type("rep_completed")), 2)

            # 结束后可以直接重新开始（动作保留），计数从 0 起
            ack = await harness.command({"type": "start_counting", "request_id": "r10"})
            self.assertTrue(ack["ok"])
            self.assertEqual((ack["state"], ack["rep_count"], ack["exercise"]), ("COUNTING", 0, "lateral_raise"))

            ack = await harness.command({"type": "close_mirror", "request_id": "r11"})
            self.assertTrue(ack["ok"])
            await harness._wait_for(lambda m: m["type"] == "mirror_closed")
            self.assertTrue(session.close_requested)

    async def test_latest_frame_wins_and_no_queue_builds_up(self):
        model = FakeModel(infer_seconds=0.08)  # 慢模型：处理一帧要 80 毫秒，远跟不上灌帧的速度
        async with Harness(model) as harness:
            session = harness.session
            for offset in range(12):  # 连续灌 12 帧不等处理：槽里永远只有最新的一帧
                harness.submit(100 + offset, 10.0 + offset * 0.066)
            await asyncio.sleep(0.5)
            metrics = session.metrics()
            self.assertEqual(metrics["received_frames"], 12)
            self.assertGreaterEqual(metrics["dropped_frames"], 5)
            self.assertLessEqual(metrics["pending_frames"], 1)
            self.assertLess(model.calls, 12)
            self.assertLessEqual(metrics["queue_wait_ms"]["p95"], 500.0)

    async def test_bad_frames_are_reported_and_session_survives(self):
        async with Harness(FakeModel()) as harness:
            session = harness.session
            await harness.command({"type": "select_exercise", "exercise": "lateral_raise", "request_id": "a"})
            await harness.command({"type": "start_counting", "request_id": "b"})  # 计数中每一帧都会处理，没有探测帧限频
            session.submit_frame(b"\x01\x00")  # 太短
            session.submit_frame(bytes([7]) + encode_frame(1, 5.0, b"\xff\xd8x")[1:])  # 协议版本不对
            session.submit_frame(encode_frame(1, 5.0, b"not a jpeg"))  # 不是 JPEG
            harness.submit(1, 1.0)  # 合法，会被处理
            harness.submit(1, 1.066)  # 帧编号重复
            harness.submit(2, 1.0)  # 时间戳没递增
            harness.submit(3, 1.066, BAD_JPEG)  # JPEG 数据损坏
            await harness._until(lambda: session.metrics()["decode_errors"] == 1)
            harness.submit(4, 1.132)  # 坏帧之后的好帧照常处理，会话没有坏掉
            await harness._until(lambda: session.metrics()["processed_frames"] == 2)
            metrics = session.metrics()
            self.assertEqual((metrics["received_frames"], metrics["processed_frames"]), (3, 2))  # 过了协议校验 3 帧，其中 1 帧解码失败
            self.assertEqual(metrics["rejected_frames"], 5)
            self.assertEqual(metrics["decode_errors"], 1)
            self.assertEqual(metrics["sequence_errors"], {"frame_id": 1, "timestamp": 1})
            self.assertTrue({"bad_frame", "frame_id_not_increasing", "timestamp_not_monotonic", "frame_decode_failed"}
                            <= set(harness.errors()))
            self.assertEqual(session.state, TrainingState.COUNTING)

    async def test_unknown_and_malformed_commands(self):
        async with Harness(FakeModel()) as harness:
            harness.session.submit_command("not json")
            harness.session.submit_command(json.dumps({"exercise": "lateral_raise"}))
            harness.session.submit_command(json.dumps({"type": "fly", "request_id": "x"}))
            await asyncio.sleep(0.1)
            self.assertEqual(harness.errors(), ["bad_request", "bad_request", "unknown_command"])
            self.assertEqual(harness.session.state, TrainingState.MIRROR_OPEN)

    async def test_pause_drops_frames_captured_before_it(self):
        async with Harness(FakeModel()) as harness:
            session = harness.session
            await harness.command({"type": "select_exercise", "exercise": "shoulder_press", "request_id": "a"})
            await harness.command({"type": "start_counting", "request_id": "b"})
            # 一帧还在槽里没处理时就下达暂停：推理线程先执行命令，这帧随之作废
            harness.submit(1, 1.0)
            await harness.command({"type": "pause_counting", "request_id": "c"})
            await asyncio.sleep(0.1)
            self.assertEqual(session.metrics()["processed_frames"], 0)
            self.assertEqual(session.metrics()["pending_frames"], 0)


if __name__ == "__main__":
    unittest.main()
