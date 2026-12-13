"""端到端测试：真实启动 FastAPI 服务，加载真实 YOLO 模型，用真实的 WebSocket 客户端连接。

不需要摄像头：送的帧是空白图，所以只验证服务、协议、会话和资源清理，不验证动作识别（那要真人）。
模型文件不存在或者没装 torch 时跳过。
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import uvicorn
import websockets

from config import BACKEND_DIR, load_config
from frame_protocol import MAX_FRAME_BYTES, PROTOCOL_VERSION, encode_frame
from main import create_app

BLANK_JPEG = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
MODEL_PATH = BACKEND_DIR / "models" / "yolo11n-pose.pt"


class LiveServerTestCase(unittest.TestCase):
    """整个类共用一个服务实例：模型只加载一次，顺便验证「模型只加载一次」。"""

    @classmethod
    def setUpClass(cls) -> None:
        if not MODEL_PATH.is_file():
            raise unittest.SkipTest("模型文件不存在，跳过真实服务测试")
        try:
            import torch  # noqa: F401
            import ultralytics  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("没装 torch / ultralytics，跳过真实服务测试")
        cls._trace_env = os.environ.get("MIRROR_TRACE")
        os.environ["MIRROR_TRACE"] = "0"  # 测试不往 logs/ 里写诊断日志
        cls.config = load_config(None)
        cls.app = create_app(cls.config)
        cls.server = uvicorn.Server(uvicorn.Config(cls.app, host="127.0.0.1", port=0, log_level="warning",
                                                    access_log=False, ws_max_size=MAX_FRAME_BYTES))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 15
        while not cls.server.started and time.time() < deadline:
            time.sleep(0.05)
        assert cls.server.started, "uvicorn did not start"
        cls.port = cls.server.servers[0].sockets[0].getsockname()[1]
        cls.model_states: list[str] = []
        deadline = time.time() + 90
        while time.time() < deadline:  # 等模型加载并预热完成
            health = cls.health()
            cls.model_states.append(health["state"])
            if health["ready"] or health["error"]:
                break
            time.sleep(0.1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        cls.thread.join(timeout=15)
        if cls._trace_env is None:
            os.environ.pop("MIRROR_TRACE", None)
        else:
            os.environ["MIRROR_TRACE"] = cls._trace_env

    @classmethod
    def health(cls) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/api/health", timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))

    def url(self, path: str = "/") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    async def receive_until(self, ws, kind: str, timeout: float = 10.0) -> dict:
        """依次收消息，直到收到指定类型的那一条。"""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - asyncio.get_running_loop().time()))
            message = json.loads(raw)
            if message.get("type") == kind:
                return message
        raise AssertionError(f"no {kind} message in time")

    async def command(self, ws, command: dict) -> dict:
        await ws.send(json.dumps(command))
        return await self.receive_until(ws, "ack")

    def frames(self, count: int, start_ts: float = 5.0, fps: float = 15.0):
        for index in range(count):
            yield encode_frame(1000 + index, (start_ts + index / fps) * 1000.0, BLANK_JPEG)

    def test_01_health_reports_ready_with_timings(self):
        health = self.health()
        self.assertEqual(health["status"], "ok", health)
        self.assertTrue(health["ready"])
        self.assertIn(health["state"], ("READY", "RUNNING"))
        self.assertEqual(health["device"] if "device" in health else health["timings"]["device"], "cpu")
        timings = health["timings"]
        for key in ("model_load_ms", "first_inference_ms", "warmup_ms", "steady_inference_ms"):
            self.assertIsInstance(timings[key], (int, float), key)
        self.assertGreater(timings["first_inference_ms"], 500)  # 首次推理的一次性初始化确实被预热跑掉了
        self.assertEqual(health["protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(health["exercises"], ["lateral_raise", "shoulder_press"])
        self.assertIsNone(health["active_session"])
        # 服务先起来，模型在后台加载，过程可见。机器很闲、模型又已在系统缓存里时会加载得太快，
        # 第一次轮询就可能已经是预热中：只要还没就绪，都算「过程可见」
        self.assertIn(self.model_states[0], ("MODEL_LOADING", "MODEL_WARMING_UP"))

    def test_01b_health_can_be_read_from_a_page_opened_as_a_file(self):
        # 双击 index.html 打开时页面的来源是「null」：服务端要回一个允许跨源读取的头，
        # 否则浏览器拦下这次查询，页面会一直以为服务没启动
        request = urllib.request.Request(self.url("/api/health"), headers={"Origin": "null"})
        with urllib.request.urlopen(request, timeout=5) as response:
            self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), "*")

    def test_02_websocket_session_end_to_end(self):
        before = self.health()["timings"]["inference_count"]

        async def run():
            async with websockets.connect(self.ws_url(), max_size=MAX_FRAME_BYTES) as ws:
                ready = await self.receive_until(ws, "server_ready")
                self.assertEqual(ready["state"], "MIRROR_OPEN")
                self.assertEqual(sorted(ready["exercises"]), ["lateral_raise", "shoulder_press"])
                await asyncio.sleep(1.1)
                self.assertEqual(self.health()["active_session"]["state"], "MIRROR_OPEN")

                # 未开始训练时也能送帧：只会得到姿态，不会计数
                for data in self.frames(3):
                    await ws.send(data)
                update = await self.receive_until(ws, "pose_update")
                self.assertFalse(update["valid_pose"])
                self.assertEqual(update["reason"], "NO_PERSON")
                self.assertIsNone(update["exercise"])
                self.assertEqual(update["image"], {"w": 640, "h": 480})
                self.assertEqual(len(update["keypoints"]), 17)
                self.assertGreater(update["infer_ms"], 1.0)

                ack = await self.command(ws, {"type": "start_counting", "request_id": "s1"})
                self.assertFalse(ack["ok"])
                ack = await self.command(ws, {"type": "select_exercise", "exercise": "shoulder_press", "request_id": "s2"})
                self.assertTrue(ack["ok"])
                ack = await self.command(ws, {"type": "start_counting", "request_id": "s3"})
                self.assertTrue(ack["ok"])
                self.assertEqual((ack["state"], ack["rep_count"]), ("COUNTING", 0))

                # 推 2 秒帧：每帧都有姿态回传（只留最新，所以收到的会比发的少），空白图不会产生计数
                sent = 0
                for data in self.frames(30, start_ts=7.0):
                    await ws.send(data)
                    sent += 1
                    await asyncio.sleep(1 / 30)
                deadline = asyncio.get_running_loop().time() + 3
                while asyncio.get_running_loop().time() < deadline:
                    message = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
                    self.assertNotEqual(message["type"], "rep_completed")
                    if message["type"] == "metrics":
                        break
                metrics = await self.receive_until(ws, "metrics")
                self.assertEqual(metrics["state"], "COUNTING")
                self.assertGreater(metrics["processed_frames"], 0)
                self.assertLessEqual(metrics["pending_frames"], 1)
                self.assertGreater(metrics["infer_ms"]["p50"], 1.0)

                ack = await self.command(ws, {"type": "pause_counting", "request_id": "s4"})
                self.assertEqual(ack["state"], "PAUSED")
                ack = await self.command(ws, {"type": "resume_counting", "request_id": "s5"})
                self.assertEqual(ack["state"], "COUNTING")
                ack = await self.command(ws, {"type": "end_training", "request_id": "s6"})
                self.assertEqual((ack["state"], ack["rep_count"]), ("TRAINING_ENDED", 0))
                summary = await self.receive_until(ws, "session_summary")
                self.assertEqual((summary["rep_count"], summary["exercise"]), (0, "shoulder_press"))
                ack = await self.command(ws, {"type": "close_mirror", "request_id": "s7"})
                self.assertTrue(ack["ok"])
                await self.receive_until(ws, "mirror_closed")
            # 连接断开：会话被清理，健康检查里不再有活动会话
            deadline = time.time() + 5
            while time.time() < deadline and self.health()["active_session"] is not None:
                time.sleep(0.05)
            self.assertIsNone(self.health()["active_session"])
            # 模型只加载一次：整个测试期间状态只往前走（加载中 → 预热中 → 就绪），从来没有退回「加载中」
            order = list(self.model_states)
            self.assertIn(order[0], ("MODEL_LOADING", "MODEL_WARMING_UP"))  # 同上：可能错过加载中这一步
            after_warmup = order[order.index("MODEL_WARMING_UP"):] if "MODEL_WARMING_UP" in order else order[1:]
            self.assertNotIn("MODEL_LOADING", after_warmup)
            # 服务的推理计数是累加的、不随会话重置：这一轮的增量至少等于会话里处理过的帧数
            # （这里不卡吞吐量：本机推理耗时随负载在 40–100 毫秒之间浮动）
            served = self.health()["timings"]["inference_count"] - before
            self.assertGreaterEqual(served, metrics["processed_frames"])

        asyncio.run(run())

    def test_03_second_connection_is_rejected(self):
        async def run():
            async with websockets.connect(self.ws_url(), max_size=MAX_FRAME_BYTES) as first:
                await self.receive_until(first, "server_ready")
                async with websockets.connect(self.ws_url(), max_size=MAX_FRAME_BYTES) as second:
                    message = json.loads(await asyncio.wait_for(second.recv(), timeout=5))
                    self.assertEqual((message["type"], message["code"]), ("error", "session_exists"))
                    self.assertTrue(message["fatal"])
        asyncio.run(run())

    def test_04_unexpected_disconnect_releases_the_session(self):
        async def run():
            ws = await websockets.connect(self.ws_url(), max_size=MAX_FRAME_BYTES)
            await self.receive_until(ws, "server_ready")
            await self.command(ws, {"type": "select_exercise", "exercise": "lateral_raise"})
            await self.command(ws, {"type": "start_counting"})
            for data in self.frames(10, start_ts=20.0):  # 不等处理，直接灌帧后立刻断开：不留悬挂的推理
                await ws.send(data)
            await ws.close(code=1001)
            deadline = time.time() + 5
            while time.time() < deadline and self.health()["active_session"] is not None:
                time.sleep(0.05)
            self.assertIsNone(self.health()["active_session"])
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
