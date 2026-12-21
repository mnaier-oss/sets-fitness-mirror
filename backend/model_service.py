"""姿态模型的生命周期：加载 → 预热 → 就绪 → 运行 → 停止，外加推理耗时统计。

服务启动时在后台线程里加载并预热模型，进度对外可见：
    STARTING → MODEL_LOADING → MODEL_WARMING_UP → READY → RUNNING → STOPPED
任何一步失败都进入 ERROR 并记下原因；没就绪就不会报告 READY，也不允许推理。

模型加载、预热和不同会话的推理使用同一个线程，复用设备上下文。
"""
from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from pose_processor import PoseEstimator

log = logging.getLogger("mirror.model")

WARMUP_ROUNDS = 3  # 预热轮数
STEADY_SAMPLES = 10  # 预热之后，再跑这么多次取稳态耗时
RECENT_INFERENCE_SAMPLES = 240  # 滚动保留最近这么多帧的推理耗时（约 15 秒）


class ModelState(str, Enum):
    STARTING = "STARTING"
    MODEL_LOADING = "MODEL_LOADING"
    MODEL_WARMING_UP = "MODEL_WARMING_UP"
    READY = "READY"
    RUNNING = "RUNNING"  # 就绪之后已经有会话用过它
    STOPPED = "STOPPED"
    ERROR = "ERROR"


def timing_stats(values) -> dict[str, Any]:
    """一组毫秒耗时的摘要：条数、P50、P95、均值、最大值。"""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return {"n": 0, "p50": None, "p95": None, "mean": None, "max": None}
    return {
        "n": len(ordered),
        "p50": round(statistics.median(ordered), 1),
        "p95": round(ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)], 1),
        "mean": round(statistics.fmean(ordered), 1),
        "max": round(ordered[-1], 1),
    }


class PoseModelService:
    """持有一个 PoseEstimator，负责它的一生：什么时候加载、什么时候算就绪、什么时候释放。"""

    def __init__(self, config, estimator: PoseEstimator | None = None) -> None:
        self._config = config
        self._estimator = estimator if estimator is not None else PoseEstimator(config.pose, load=False)
        self._model_name = Path(str(config.pose.model_path)).name
        self._state = ModelState.STARTING
        self._error: str | None = None
        self._state_lock = threading.Lock()  # 保护状态和统计字段
        self._infer_lock = threading.Lock()  # 推理串行：模型同一时刻只被一个线程调用
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pose-model")
        self._startup: Future | None = None
        self._released = False
        self._recent: deque[float] = deque(maxlen=RECENT_INFERENCE_SAMPLES)
        self._inference_count = 0
        self.timings: dict[str, Any] = {
            "model": self._model_name,
            "device": None,
            "model_load_ms": None,
            "first_inference_ms": None,
            "warmup_ms": None,
            "steady_inference_ms": None,  # 预热末尾连续 10 次空白帧推理的中位数
        }

    # ---- 对外 ----

    @property
    def state(self) -> ModelState:
        with self._state_lock:
            return self._state

    @property
    def ready(self) -> bool:
        return self.state in (ModelState.READY, ModelState.RUNNING)

    def start(self) -> None:
        """在后台线程里加载并预热模型。服务可以先起来对外报告进度。"""
        with self._infer_lock:
            if self._startup is None and not self._released:
                self._startup = self._worker.submit(self._load_and_warm_up)

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        """阻塞等到加载和预热结束（或失败）。启动脚本和测试用。"""
        if self._startup is not None:
            wait([self._startup], timeout=timeout)
        return self.ready

    def infer(self, image_bgr: np.ndarray) -> tuple[list, float]:
        """推理并返回（检测结果, 耗时毫秒）。没就绪时抛 RuntimeError。"""
        state = self.state
        if not self.ready:
            raise RuntimeError(f"model not ready (state={state.value})")
        with self._infer_lock:
            if self._released:
                raise RuntimeError("model stopped")
            start = time.perf_counter()
            detections = self._worker.submit(self._estimator.infer, image_bgr).result()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
        with self._state_lock:
            self._recent.append(elapsed_ms)
            self._inference_count += 1
            if self._state is ModelState.READY:
                self._state = ModelState.RUNNING
        return detections, elapsed_ms

    def release(self) -> None:
        with self._infer_lock:
            if self._released:
                return
            self._released = True
            try:
                self._worker.submit(self._estimator.release).result()
            finally:
                self._worker.shutdown(wait=True)
        with self._state_lock:
            if self._state is not ModelState.ERROR:
                self._state = ModelState.STOPPED
        log.info("model released")

    def snapshot(self) -> dict[str, Any]:
        """健康检查用的完整状态。"""
        with self._state_lock:
            recent = list(self._recent)
            return {
                "state": self._state.value,
                "ready": self._state in (ModelState.READY, ModelState.RUNNING),
                "error": self._error,
                "timings": {**self.timings, "inference": timing_stats(recent), "inference_count": self._inference_count},
            }

    # ---- 内部 ----

    def _set(self, state: ModelState) -> None:
        with self._state_lock:
            self._state = state
        log.info("model state: %s", state.value)

    def _load_and_warm_up(self) -> None:
        try:
            self._set(ModelState.MODEL_LOADING)
            start = time.perf_counter()
            self._estimator.load()
            self.timings["model_load_ms"] = round((time.perf_counter() - start) * 1000.0)
            self.timings["device"] = self._estimator.device

            self._set(ModelState.MODEL_WARMING_UP)
            # 和正式推理走同一条路径、用同样的画面尺寸
            height, width = PoseEstimator.WARMUP_SIZE
            blank = np.full((height, width, 3), 114, dtype=np.uint8)
            start = time.perf_counter()
            self._estimator.infer(blank)
            self.timings["first_inference_ms"] = round((time.perf_counter() - start) * 1000.0)

            start = time.perf_counter()
            self._estimator.warmup(rounds=WARMUP_ROUNDS)
            self.timings["warmup_ms"] = round((time.perf_counter() - start) * 1000.0)

            samples = []
            for _ in range(STEADY_SAMPLES):
                tick = time.perf_counter()
                self._estimator.infer(blank)
                samples.append((time.perf_counter() - tick) * 1000.0)
            self.timings["steady_inference_ms"] = round(statistics.median(samples), 1)
            with self._state_lock:
                self._recent.extend(samples)

            self._set(ModelState.READY)
            log.info("model READY on %s | load %s ms | first inference %s ms | warm-up %s ms | steady %s ms",
                     self.timings["device"], self.timings["model_load_ms"], self.timings["first_inference_ms"],
                     self.timings["warmup_ms"], self.timings["steady_inference_ms"])
        except Exception as exc:  # 加载或预热的任何失败都要明确报告，绝不假装就绪
            with self._state_lock:
                self._error = f"{type(exc).__name__}: {exc}"
            self._set(ModelState.ERROR)
            log.exception("model failed to load or warm up")
