"""一个健身镜会话：一条 WebSocket 连接背后的全部状态。

数据流：浏览器发来的二进制帧 → 帧槽 → 推理线程（解码 → YOLO → 选主体 → 坐标 → 特征 → 状态机）→ 出站消息 → WebSocket

- 帧槽容量为 1：新帧覆盖还没开始处理的旧帧（只留最新一帧），正在推理的那一帧不打断
- 推理在独立线程里串行执行；控制命令也由这个线程按到达顺序执行，
  所以「暂停 / 结束」和「状态机更新」天然互斥，旧帧不会在暂停之后继续计数
- 每条命令都有状态保护：重复的开始、暂停、结束不会重复执行，回一个 ignored 的确认
- 计数事件和确认走有序队列（不丢、不乱序）；姿态和指标只保留最新一条
- 所有动作时间判断用浏览器帧携带的抓帧时间戳；Python 自己的时钟只用来算排队等待和帧率

训练状态：
    MIRROR_OPEN      已连接，未开始计数。只低频处理探测帧，用来提示用户站位，不运行动作状态机
    COUNTING         计数中
    PAUSED           暂停：可选实时预览，不提取运动特征、不计数
    TRAINING_ENDED   已结束：不能再计数，要重新「开始计数」才行
"""
from __future__ import annotations

import asyncio
import cv2
import json
import logging
import math
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import numpy as np

from diagnostics import TraceRecorder, frame_record
from exercise_manager import RECOGNIZERS, ExerciseManager
from frame_protocol import FramePacket, FrameSequence, decode_frame
from model_service import timing_stats
from pipeline import PosePipeline

log = logging.getLogger("mirror.session")

PROBE_MIN_INTERVAL = 0.4  # 还没开始训练时，最多每 0.4 秒处理一帧探测帧
RECENT_SAMPLES = 240  # 滚动保留最近这么多帧的耗时统计
MIN_IMAGE_SIDE, MAX_IMAGE_SIDE = 16, 4096
MAX_CONSECUTIVE_FAILURES = 5  # 连续这么多帧处理出错就算致命：这个会话不再计数，等前端重新连接

ERRORS = {
    "unknown_command": "不认识的控制命令",
    "bad_request": "控制消息格式不对",
    "bad_frame": "图像帧格式不对，已丢弃",
    "frame_id_not_increasing": "帧编号没有递增，已丢弃",
    "timestamp_not_monotonic": "抓帧时间戳没有递增，已丢弃",
    "frame_decode_failed": "图像解码失败，已丢弃",
    "model_not_ready": "模型还没有准备好，请稍等",
    "unknown_exercise": "不认识的动作",
    "no_exercise_selected": "请先选择动作",
    "not_allowed_while_counting": "训练进行中不能做这个操作，请先结束训练",
    "already_paused": "训练已经暂停，请点「继续」或「结束训练」",
    "not_paused": "现在没有在暂停",
    "internal_error": "本地识别出错了，请点「重新连接」；反复出现时请看服务窗口里的报错",
}


class TrainingState(str, Enum):
    MIRROR_OPEN = "MIRROR_OPEN"
    COUNTING = "COUNTING"
    PAUSED = "PAUSED"
    TRAINING_ENDED = "TRAINING_ENDED"


def decode_jpeg(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("图像解码失败")
    height, width = image.shape[:2]
    if not (MIN_IMAGE_SIDE <= width <= MAX_IMAGE_SIDE and MIN_IMAGE_SIDE <= height <= MAX_IMAGE_SIDE):
        raise ValueError(f"图像尺寸异常：{width}x{height}")
    return image


def _nullify(value):
    """JSON 里不能出现 NaN / inf：递归换成 None（输出成 null）。"""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _nullify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_nullify(item) for item in value]
    return value


@dataclass(frozen=True)
class QueuedFrame:
    """帧槽里的一帧：协议解出来的帧 + 它到达后端的时刻（Python 时钟，只用来算排队等待）。"""

    packet: FramePacket
    received_at: float


class MirrorSession:
    def __init__(self, model, config, loop: asyncio.AbstractEventLoop, trace: TraceRecorder | None = None) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self.created_at = time.time()
        self._model = model
        self._loop = loop
        self._state = TrainingState.MIRROR_OPEN
        self._exercise: str | None = None
        self._manager = ExerciseManager(config)
        self._config = config
        self._lesson = self._learned = self._custom = None
        self._live_preview = False
        self._paused_preview = False
        self._pipeline = PosePipeline(config)
        self._sequence = FrameSequence()
        # 帧槽（容量 1）
        self._slot_lock = threading.Lock()
        self._slot: QueuedFrame | None = None
        # 推理线程
        self._commands: queue.Queue = queue.Queue()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # 出站队列：工作线程经 call_soon_threadsafe 投递，只在事件循环线程里读写
        self._out_wakeup: asyncio.Event | None = None
        self._ordered: deque = deque()
        self._pending_pose: dict | None = None
        self._pending_metrics: dict | None = None
        self._closed = False
        self._close_requested = False
        # 统计（工作线程写，事件循环线程读）
        self._stats_lock = threading.Lock()
        self._stats = {"received_frames": 0, "processed_frames": 0, "dropped_frames": 0, "rejected_frames": 0,
                       "ignored_frames": 0, "decode_errors": 0, "reps": 0}
        self._infer_ms: deque = deque(maxlen=RECENT_SAMPLES)
        self._wait_ms: deque = deque(maxlen=RECENT_SAMPLES)
        self._received_at: deque = deque(maxlen=900)
        self._processed_at: deque = deque(maxlen=900)
        self._capture_gaps: deque = deque(maxlen=RECENT_SAMPLES)  # 相邻两帧的抓帧间隔（毫秒）
        self._last_capture_ts: float | None = None
        self._last_error_at: dict[str, float] = {}
        self._last_probe_at = 0.0
        self._reps: list[dict] = []
        self._active_seconds = 0.0
        self._counting_since: float | None = None
        self._failures = 0  # 连续处理出错的帧数
        self._fatal = False  # 连续出错到上限：这个会话不再计数，等前端重新连接
        # 诊断日志：逐帧记录各个环节的数值，只看不参与判断（测试里可以传一个关掉的）
        self._trace = trace if trace is not None else TraceRecorder(self.session_id)
        self._trace_event({
            "type": "session", "wall": self.created_at, "session_id": self.session_id,
            "model": {"imgsz": config.pose.img_size, "conf": config.pose.box_confidence,
                      "keypoint_conf": config.pose.keypoint_confidence,
                      "max_det": config.pose.max_detections, "iou": config.pose.nms_iou,
                      "device": str(getattr(model, "device", config.pose.device))},
        })

    # ---- 事件循环线程调用的部分 ----

    @property
    def state(self) -> TrainingState:
        return self._state

    @property
    def exercise(self) -> str | None:
        return self._exercise

    @property
    def close_requested(self) -> bool:
        return self._close_requested

    @property
    def closed(self) -> bool:
        return self._closed

    def start(self) -> None:
        """启动推理线程。必须在事件循环线程里调用。"""
        self._out_wakeup = asyncio.Event()
        self._thread = threading.Thread(target=self._run, name=f"mirror-session-{self.session_id}", daemon=True)
        self._thread.start()

    def announce(self) -> None:
        self._post({
            "type": "server_ready", "session_id": self.session_id, "state": self._state.value,
            "exercises": sorted(RECOGNIZERS), "exercise": self._exercise,
        })

    def submit_frame(self, data: bytes) -> None:
        """收到的二进制帧：校验后放进帧槽。槽里已经有帧就覆盖它。"""
        if self._closed:
            return
        try:
            packet = decode_frame(data)
        except ValueError as exc:
            self._bump("rejected_frames")
            self._post_error("bad_frame", str(exc))
            return
        problem = self._sequence.check(packet.frame_id, packet.capture_ts)
        if problem is not None:
            self._bump("rejected_frames")
            self._post_error(problem, f"frame_id={packet.frame_id}")
            return
        received_at = time.perf_counter()
        with self._stats_lock:
            self._stats["received_frames"] += 1
            self._received_at.append(received_at)
        stamped = QueuedFrame(packet, received_at)
        with self._slot_lock:
            if self._slot is not None:
                with self._stats_lock:
                    self._stats["dropped_frames"] += 1
            self._slot = stamped
        self._wake.set()

    def submit_command(self, text: str) -> None:
        """收到的 JSON 控制消息：交给推理线程按顺序执行。"""
        if self._closed:
            return
        try:
            cmd = json.loads(text)
        except json.JSONDecodeError:
            self._enqueue({"type": "error", "code": "bad_request", "message": ERRORS["bad_request"], "fatal": False})
            return
        if not isinstance(cmd, dict) or not isinstance(cmd.get("type"), str):
            self._enqueue({"type": "error", "code": "bad_request", "message": ERRORS["bad_request"], "fatal": False})
            return
        self._commands.put(cmd)
        self._wake.set()

    async def sender(self, send_text: Callable[[str], Any]) -> None:
        """把出站消息按顺序发出去：事件和确认有序，姿态和指标只发最新的一条。

        一条消息序列化失败只丢这一条，发送任务不能就此结束（否则之后的计数事件全都发不出去）。
        发送本身失败说明连接已经不能用：任务结束，由连接的处理流程收尾。
        """
        assert self._out_wakeup is not None
        while True:
            await self._out_wakeup.wait()
            self._out_wakeup.clear()
            while self._ordered:
                if not await self._send(send_text, self._ordered.popleft()):
                    return
            if self._pending_metrics is not None:
                message, self._pending_metrics = self._pending_metrics, None
                if not await self._send(send_text, message):
                    return
            if self._pending_pose is not None:
                message, self._pending_pose = self._pending_pose, None
                if not await self._send(send_text, message):
                    return

    async def _send(self, send_text: Callable[[str], Any], message: dict) -> bool:
        """发一条消息。连接还能用返回 True。"""
        try:
            text = self._dumps(message)
        except Exception:
            log.exception("session %s: dropping a message that cannot be serialised: %s", self.session_id,
                          message.get("type"))
            self._enqueue({"type": "error", "code": "internal_error", "message": ERRORS["internal_error"],
                           "detail": "有一条消息无法发送", "fatal": False})
            return True
        try:
            await send_text(text)
        except Exception:
            log.warning("session %s: outbound send failed; stopping the sender", self.session_id, exc_info=True)
            return False
        return True

    def _dumps(self, message: dict) -> str:
        try:
            return json.dumps(message, ensure_ascii=False, allow_nan=False)
        except ValueError:  # NaN / inf：换成 null 再发，不能让整条消息丢掉
            return json.dumps(_nullify(message), ensure_ascii=False, allow_nan=False)

    async def metrics_loop(self, interval: float = 1.0) -> None:
        """每秒发一次指标。没有帧进来的空闲时段不发（没东西可报）。"""
        last_received = -1
        while True:
            await asyncio.sleep(interval)
            if self._closed:
                return
            try:
                metrics = self.metrics()
                if metrics["received_frames"] == last_received and self._state is not TrainingState.COUNTING:
                    continue
                last_received = metrics["received_frames"]
                self._enqueue(dict(metrics, type="metrics"))
                log.info("[metrics] %s", self._dumps(metrics))
            except Exception:  # 一次指标出错不能让这个任务结束
                log.exception("session %s: metrics tick failed", self.session_id)

    def mark_closed(self) -> None:
        """连接断了：让推理线程停下，丢掉还没处理的帧。之后不再产生任何消息。"""
        self._closed = True
        self._stop.set()
        self._wake.set()
        self._take_packet()
        state = self._state.value
        log.info("session %s closed (state=%s, %s)", self.session_id, state, json.dumps(self.metrics(), ensure_ascii=False))

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def metrics(self) -> dict[str, Any]:
        with self._stats_lock:
            stats = dict(self._stats)
            infer, wait = list(self._infer_ms), list(self._wait_ms)
            now = time.perf_counter()
            received_fps = sum(1 for t in self._received_at if t > now - 1.0)
            processed_fps = sum(1 for t in self._processed_at if t > now - 1.0)
        with self._slot_lock:
            pending = 1 if self._slot is not None else 0
        return {
            "state": self._state.value,
            "exercise": self._exercise,
            "fatal": self._fatal,
            "received_fps": received_fps,
            "processed_fps": processed_fps,
            "pending_frames": pending,
            "client_frame_gaps_ms": self._gaps(),
            **stats,
            "infer_ms": timing_stats(infer),
            "queue_wait_ms": timing_stats(wait),
            "sequence_errors": {"frame_id": self._sequence.repeated_ids, "timestamp": self._sequence.non_monotonic_ts},
        }

    def snapshot(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "state": self._state.value, "exercise": self._exercise,
                "rep_count": self._manager.state().get("rep_count", 0), "connected_at": self.created_at}

    # ---- 内部：事件循环线程 ----

    def _enqueue(self, message: dict) -> None:
        if self._closed or self._out_wakeup is None:
            return
        kind = message["type"]
        if kind == "pose_update":
            self._pending_pose = message
        elif kind == "metrics":
            self._pending_metrics = message
        else:
            self._ordered.append(message)
        self._out_wakeup.set()

    def _gaps(self) -> dict[str, Any]:
        """相邻两帧的抓帧间隔（毫秒）。帧被跳过时间隔照实变大，能看出丢帧。"""
        gaps = self._capture_gaps
        return timing_stats(gaps) if gaps else timing_stats([])

    # ---- 内部：工作线程 ----

    def _post(self, message: dict) -> None:
        """工作线程 → 事件循环线程。连接已经关闭就丢弃。"""
        if self._closed:
            return
        try:
            self._loop.call_soon_threadsafe(self._enqueue, message)
        except RuntimeError:  # 事件循环已经停了
            pass

    def _post_error(self, code: str, detail: str = "", request_id=None, fatal: bool = False,
                    force: bool = False) -> None:
        """同一种错误半秒内只报一次，免得坏帧刷屏。致命错误必须送达，不受限频影响。"""
        now = time.perf_counter()
        if not force and now - self._last_error_at.get(code, -1.0) < 0.5:
            return
        self._last_error_at[code] = now
        self._post({"type": "error", "code": code, "message": ERRORS.get(code, code), "detail": detail,
                    "request_id": request_id, "fatal": fatal})

    def _bump(self, key: str) -> None:
        with self._stats_lock:
            self._stats[key] += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=0.25)
            self._wake.clear()
            while not self._stop.is_set():
                try:
                    cmd = self._commands.get_nowait()
                except queue.Empty:
                    break
                self._apply(cmd)
            packet = self._take_packet()
            if packet is not None:
                self._process_safely(packet)
        self._take_packet()
        self._close_trace()

    def _process_safely(self, queued: QueuedFrame) -> None:
        """一帧处理出错，推理线程不能跟着死掉（否则连接还在，却永远不再工作）。

        记日志、告诉前端、把平滑和状态机放回安全状态，然后继续处理下一帧。已经确认的次数保留；
        连续出错到上限就进入致命状态，这个会话不再计数，直到前端重新连接。
        """
        try:
            self._process(queued)
        except Exception as exc:
            self._failures += 1
            log.exception("session %s: frame processing failed (%d in a row)", self.session_id, self._failures)
            self._pipeline.reset()  # 不带着半截的平滑状态继续
            if self._state is TrainingState.COUNTING:
                self._manager.abort_cycles("INTERNAL_ERROR")  # 做到一半的动作作废，避免之后被错误地计数
            self._fatal = self._failures >= MAX_CONSECUTIVE_FAILURES
            self._post_error("internal_error", f"{type(exc).__name__}: {exc}"[:200], fatal=self._fatal,
                            force=self._fatal)
        else:
            self._failures = 0

    def _take_packet(self) -> QueuedFrame | None:
        with self._slot_lock:
            packet, self._slot = self._slot, None
        return packet

    def _apply(self, cmd: dict) -> None:
        kind = cmd.get("type")
        if self._fatal and kind != "close_mirror":
            # 致命错误之后，这个会话不再接受会影响计数的命令；前端收到后会重新连接
            self._post({"type": "error", "code": "internal_error", "message": ERRORS["internal_error"],
                        "request_id": cmd.get("request_id"), "fatal": True})
            return
        handler = self._HANDLERS.get(kind)
        if handler is None:
            self._post({"type": "error", "code": "unknown_command", "message": ERRORS["unknown_command"],
                        "request_id": cmd.get("request_id"), "fatal": False})
            return
        try:
            ack, extra = handler(self, cmd)
        except Exception:
            log.exception("command %s failed", kind)
            ack, extra = self._ack(cmd, ok=False, error="internal_error"), []
        self._post(ack)
        for message in extra:
            self._post(message)
        self._trace_event({"type": "command", "wall": time.time(), "command": kind, "ok": ack.get("ok"),
                           "ignored": ack.get("ignored"), "error": ack.get("error"),
                           "state": self._state.value, "exercise": self._exercise,
                           "rep_count": ack.get("rep_count")})

    def _ack(self, cmd: dict, ok: bool = True, error: str | None = None, ignored: bool = False) -> dict:
        return {
            "type": "ack", "request_id": cmd.get("request_id"), "command": cmd.get("type"),
            "ok": ok, "ignored": ignored, "error": error, "message": ERRORS.get(error) if error else None,
            "state": self._state.value, "exercise": self._exercise,
            "rep_count": self._manager.state().get("rep_count", 0),
        }

    def _set_state(self, state: TrainingState) -> None:
        self._state = state
        if state is not TrainingState.PAUSED:
            self._paused_preview = False
        self._take_packet()  # 状态切换之前抓的帧已经过期，不让它参与新状态
        log.info("session %s: %s (exercise=%s, reps=%d)", self.session_id, state.value, self._exercise,
                 self._stats["reps"])

    def _accumulate(self) -> None:
        if self._counting_since is not None:
            self._active_seconds += time.perf_counter() - self._counting_since
            self._counting_since = None

    def _cmd_lesson(self, cmd):
        # Reuse the lab's guided workflow in the existing mirror session.
        if self._state in (TrainingState.COUNTING, TrainingState.PAUSED):
            return self._ack(cmd, ok=False, error="not_allowed_while_counting"), []
        from motion_lab import Lesson
        op = cmd.get("op")
        if op == "teach":
            start_at = cmd.get("start_at", 0.)
            if type(start_at) not in (float, int) or not 0 <= start_at < 1e10:
                return self._ack(cmd, ok=False, error="bad_request"), []
            self._lesson = Lesson()
            self._lesson.command(dict(op="teach", guided=True, joint=True, start_at=start_at))
            self._pipeline.reset()
        elif op == "cancel":
            self._lesson = None
        elif op != "preview":
            return self._ack(cmd, ok=False, error="unknown_command"), []
        self._live_preview = True
        self._set_state(TrainingState.MIRROR_OPEN)
        return self._ack(cmd), []

    def _teach_frame(self, frame):
        try:
            status = self._lesson.update(frame)["guide"]
            if not status["review"]:
                return status
            self._post(dict(type="lesson", stage="checking", hint=status["hint"]))
            result = self._lesson.command({"op":"review"})
            if "template" not in result:
                self._post(dict(type="lesson", stage="teach", **result["guide"]))
                return result["guide"]
            from motion_path import Template
            self._learned = Template.parse(result["template"])
            self._exercise = "learned"
            warn = bool(result["stats"]["ranking"][0]["failed"])
            self._post(dict(type="lesson", stage="done", warning=warn))
        except ValueError as exc:
            self._post(dict(type="lesson", stage="failed", hint=str(exc)))
        except Exception:
            log.exception("lesson failed")
            self._post(dict(type="lesson", stage="failed", hint="学习中断，请重新示范"))
        self._lesson = None
        return None

    def _progress(self, features):
        # Display-only normalization of the existing recognition features.
        arms = [features.left, features.right]
        if not all(a.valid for a in arms):
            return None
        if self._exercise=="lateral_raise":
            cfg = self._config.lateral_raise
            lo,hi = cfg.return_angle,cfg.top_angle
            values = [a.raise_angle for a in arms]
        elif self._exercise=="shoulder_press":
            cfg = self._config.shoulder_press
            lo,hi = cfg.bottom_height,cfg.top_height
            values = [a.wrist_height for a in arms]
        else:
            return None
        if hi<=lo or not all(math.isfinite(v) for v in values):
            return None
        return sum(max(0.,min(1.,(x-lo)/(hi-lo))) for x in values)/2

    def _cmd_select_exercise(self, cmd: dict):
        name = cmd.get("exercise") or self._exercise
        if name not in RECOGNIZERS and not (name=="learned" and self._learned is not None):
            return self._ack(cmd, ok=False, error="unknown_exercise" if name else "no_exercise_selected"), []
        if self._state in (TrainingState.COUNTING, TrainingState.PAUSED):
            return self._ack(cmd, ok=False, error="not_allowed_while_counting"), []
        self._exercise = name
        return self._ack(cmd), []

    def _cmd_start_counting(self, cmd: dict):
        if self._state is TrainingState.COUNTING:
            return self._ack(cmd, ignored=True), []  # 已经在计数：重复的「开始」不重复启动
        if self._state is TrainingState.PAUSED:
            return self._ack(cmd, ok=False, error="already_paused"), []
        name = cmd.get("exercise") or self._exercise
        if name not in RECOGNIZERS and not (name=="learned" and self._learned is not None):
            return self._ack(cmd, ok=False, error="unknown_exercise" if name else "no_exercise_selected"), []
        self._lesson = self._custom = None
        if name=="learned":
            from exercises.learned import Counter
            self._custom = Counter(self._learned)
            self._manager = self._custom.manager
        else:
            self._manager = ExerciseManager(self._config)
            self._manager.start_exercise(name)
        self._pipeline.reset()  # 不沿用探测阶段的平滑状态
        self._exercise = name
        self._reps = []
        self._active_seconds = 0.0
        self._counting_since = time.perf_counter()
        self._set_state(TrainingState.COUNTING)
        return self._ack(cmd), []

    def _cmd_pause_counting(self, cmd: dict):
        if self._state is not TrainingState.COUNTING:
            return self._ack(cmd, ignored=True), []
        self._manager.pause()
        self._accumulate()
        self._set_state(TrainingState.PAUSED)
        self._paused_preview = cmd.get("live_preview") is True
        return {**self._ack(cmd), "live_preview": self._paused_preview}, []

    def _cmd_resume_counting(self, cmd: dict):
        if self._state is not TrainingState.PAUSED:
            return self._ack(cmd, ignored=True), []
        self._manager.resume()  # 放弃暂停前做到一半的动作，要求回到起始姿势重新开始
        self._counting_since = time.perf_counter()
        self._set_state(TrainingState.COUNTING)
        return self._ack(cmd), []

    def _cmd_end_training(self, cmd: dict):
        if self._state not in (TrainingState.COUNTING, TrainingState.PAUSED):
            return self._ack(cmd, ignored=True), []
        if self._state is TrainingState.COUNTING:
            self._accumulate()
        final = self._manager.stop()
        self._set_state(TrainingState.TRAINING_ENDED)
        ack = self._ack(cmd)
        # 管理器停掉之后计数已经清空，确认里要报的是这一轮的最终成绩
        ack["rep_count"] = final.get("rep_count", 0)
        ack["exercise"] = final.get("exercise")
        summary = {
            "type": "session_summary", "exercise": final.get("exercise"), "rep_count": final.get("rep_count", 0),
            "active_seconds": round(self._active_seconds, 2), "reps": list(self._reps),
        }
        return ack, [summary]

    def _cmd_close_mirror(self, cmd: dict):
        if self._state is TrainingState.COUNTING:
            self._accumulate()
        self._close_requested = True
        return self._ack(cmd), [{"type": "mirror_closed", "session_id": self.session_id}]

    _HANDLERS = {
        "lesson": _cmd_lesson,
        "select_exercise": _cmd_select_exercise,
        "start_counting": _cmd_start_counting,
        "pause_counting": _cmd_pause_counting,
        "resume_counting": _cmd_resume_counting,
        "end_training": _cmd_end_training,
        "close_mirror": _cmd_close_mirror,
    }

    def _trace_frame(self, *args) -> None:
        """写一帧的诊断记录。诊断出任何问题都只是停掉记录，不能算这一帧处理失败。"""
        try:
            self._trace.write(frame_record(*args))
        except Exception:
            self._stop_trace()

    def _trace_event(self, record: dict) -> None:
        try:
            self._trace.write(record)
        except Exception:
            self._stop_trace()

    def _stop_trace(self) -> None:
        log.exception("session %s: diagnostics failed; tracing stopped", self.session_id)
        self._close_trace()

    def _close_trace(self) -> None:
        try:
            self._trace.close()
        except Exception:
            pass

    def _process(self, queued: QueuedFrame) -> None:
        packet = queued.packet
        if self._fatal:
            self._bump("ignored_frames")
            return
        state = self._state
        preview_only = state is TrainingState.PAUSED and self._paused_preview
        if not preview_only and state not in (TrainingState.MIRROR_OPEN, TrainingState.COUNTING):
            self._bump("ignored_frames")
            return
        now = time.perf_counter()
        if state is TrainingState.MIRROR_OPEN:
            if not self._live_preview and now - self._last_probe_at < PROBE_MIN_INTERVAL:
                self._bump("ignored_frames")
                return
            self._last_probe_at = now
        with self._stats_lock:
            self._wait_ms.append((now - queued.received_at) * 1000.0)
            if self._last_capture_ts is not None:
                self._capture_gaps.append((packet.capture_ts - self._last_capture_ts) * 1000.0)
            self._last_capture_ts = packet.capture_ts
        try:
            image = decode_jpeg(packet.jpeg)
        except ValueError as exc:
            self._bump("decode_errors")
            self._post_error("frame_decode_failed", str(exc))
            return
        try:
            detections, infer_ms = self._model.infer(image)
        except RuntimeError as exc:  # 模型没就绪
            self._post_error("model_not_ready", str(exc))
            return
        counting = state is TrainingState.COUNTING
        height, width = image.shape[:2]
        ui = {}
        events = []
        frame = None
        if preview_only:
            _, _, pose_frame = self._pipeline.track_pose(detections, packet.capture_ts, height, width)
            ui["preview_only"] = True
        else:
            frame = self._pipeline.process(detections, packet.capture_ts, height, width)
            pose_frame = frame.pose
            if counting and self._custom is not None:
                from motion_path import Sample
                view = self._custom.update(Sample.from_pose(frame.pose, frame.subject_id))
                events = self._custom.last_events
                limits = self._learned.limits
                ui.update(progress=view["progress"], lesson_reason=view["reason"],
                          home=limits.home, turn=limits.turn, phase=view["phase"])
            elif counting:
                events = self._manager.process(frame.features)
                ui["progress"] = self._progress(frame.features)
            elif self._lesson is not None:
                ui["guide"] = self._teach_frame(frame)
        for event in events:
            self._bump("reps")
            self._reps.append({"rep_count": event.rep_count, "capture_ts": round(event.end_ts, 3),
                               "duration": round(event.end_ts - event.start_ts, 3)})
            self._post({
                "type": "rep_completed", "event_id": event.event_id, "exercise": event.exercise,
                "rep_count": event.rep_count, "timestamp": round(event.timestamp, 3),
                "capture_ts": round(event.end_ts, 4), "duration": round(event.end_ts - event.start_ts, 3),
            })
        with self._stats_lock:
            self._processed_at.append(time.perf_counter())
            self._stats["processed_frames"] += 1
            self._infer_ms.append(infer_ms)
        machine = self._manager.state() if counting else None
        if frame is not None:
            self._trace_frame(packet, queued.received_at, infer_ms, detections, frame, events, machine, self._state.value)
        pose = pose_frame.to_dict()
        pose["valid_pose"] = pose.pop("valid")  # 对外的字段名用 valid_pose
        self._post({
            "type": "pose_update", "frame_id": packet.frame_id, "capture_ts": round(packet.capture_ts, 4),
            "infer_ms": round(infer_ms, 1), "image": {"w": int(width), "h": int(height)},
            "persons": len(detections),  # 这一帧模型找到几个「人」：调试面板用它看出画面里有没有人物照片
            "exercise": machine, **ui,
            **pose,
        })
