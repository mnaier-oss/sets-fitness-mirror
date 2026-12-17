"""真实摄像头特征验证工具：画面 → YOLO → 人体局部坐标 → 运动特征，数值直接画在画面上。

这是「真实摄像头特征验证」里程碑用的工具。要确认三件事：
  1. 空间层：骨架线画得对不对，左右臂标记（L / R）是不是对应你自己的左右手，
     橙色的两条人体坐标轴（横轴指向你身体的右侧，纵轴指向下方）是否稳定
  2. 运动层：垂臂、侧平举、举过头顶、屈肘时的抬举角、肘角、手腕高度是否符合实际；
     抬起时速度为正、放下时为负；站着不动时数值稳不稳（看括号里最近 1 秒的平均）
  3. 取景：POSE 一栏是不是 OK。不是 OK 时按原因调整站姿或机位

    python tools/feature_debug.py                               # 0 号摄像头，镜像显示
    python tools/feature_debug.py --camera 1 --width 1280 --height 720
    python tools/feature_debug.py --record recordings/stand.jsonl     # 同时录制关键点时间序列
    python tools/feature_debug.py --source 某段录像.avi --headless --limit-seconds 10   # 不开摄像头，跑一段视频

按键：q / Esc 退出，m 切换镜像，r 重置平滑状态，p 把当前数值打印到控制台，空格暂停 / 继续。
画面处理不过来时，新到的帧会直接覆盖旧帧（只保留最新的一帧），面板上的 frames skipped 就是因此丢掉的比例。
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_config  # noqa: E402
from exercise_features import FeatureReason  # noqa: E402
from exercise_manager import RECOGNIZERS, ExerciseManager  # noqa: E402
from pipeline import PosePipeline  # noqa: E402
from pose_processor import PoseEstimator  # noqa: E402
from recording import RecordingWriter, make_header  # noqa: E402

BONES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (1, 3), (0, 2), (2, 4))
ARM_LABELS = ((9, "L"), (10, "R"), (5, "L"), (6, "R"))
GREEN = (189, 243, 75)  # 和网页的强调色一致
ORANGE = (80, 170, 255)
RED = (90, 90, 240)
WHITE = (245, 245, 247)
SIDES = ("left", "right")
MEAN_METRICS = (("raise", "raise_angle"), ("elbow", "elbow_angle"), ("height", "wrist_height"),
                ("outward", "wrist_outward"))
ROWS = (("raise angle [deg]", "raise_angle", "raise", 1, True),
        ("elbow angle [deg]", "elbow_angle", "elbow", 1, True),
        ("wrist height [sw]", "wrist_height", "height", 2, True),
        ("wrist outward [sw]", "wrist_outward", "outward", 2, True),
        ("raise velocity [deg/s]", "raise_velocity", "", 1, False),
        ("wrist velocity [sw/s]", "wrist_height_velocity", "", 2, False))
HINTS = {
    "NO_PERSON": "画面里没有人，请坐到摄像头前",
    "SHOULDER_NOT_VISIBLE": "有一侧肩膀没识别到，请坐正，让双肩都在画面里",
    "TOO_FAR_OR_TURNED": "没有找到训练者：请离摄像头近一点、正对镜头（肩宽约占画面宽度的五分之一）",
    "SHOULDERS_TILTED": "肩膀歪得太多，请坐正，或把摄像头摆正",
    "TRUNK_TOO_SHORT": "人在画面里太小，请离摄像头近一点",
}
ARM_OUT_OF_VIEW = (FeatureReason.ELBOW_NOT_VISIBLE, FeatureReason.WRIST_NOT_VISIBLE)
EXERCISE_LABELS = {"lateral_raise": "侧平举", "shoulder_press": "推肩"}
POSE_WORDS = {"NO_PERSON": "画面里没有人", "SHOULDER_NOT_VISIBLE": "有肩膀没识别到",
              "TOO_FAR_OR_TURNED": "没有找到训练者", "SHOULDERS_TILTED": "肩膀歪得太多",
              "TRUNK_TOO_SHORT": "人太小或髋部不准", "SHOULDER_TOO_NARROW": "肩宽不合常理",
              "TURNED_TOO_FAR": "侧身太多", "TRUNK_TILTED": "身体倾斜太多", "FRAME_SKEWED": "肩线和躯干不垂直"}


def hint_for(frame) -> str | None:
    """给用户的调整建议：姿态无效时说原因，手臂不在画面里时提醒调整机位。"""
    if not frame.pose_valid:
        return "提示：" + HINTS.get(frame.pose.reason.value, frame.pose.reason.value)
    left, right = frame.features.left, frame.features.right
    if not left.valid and not right.valid:
        if left.reason in ARM_OUT_OF_VIEW and right.reason in ARM_OUT_OF_VIEW:
            return "提示：手臂不在画面里，请坐远一点，或把摄像头稍微往下压"
        return f"提示：手臂不可用（{left.reason.value}）"
    if not left.valid or not right.valid:
        return "提示：有一只手臂的肘或手腕没识别到，请让双臂都在画面里"
    return None


@dataclass(frozen=True)
class Stage:
    label: str
    seconds: float
    tip: str = ""  # 提示条第二行：这个动作怎么做才算标准


REPS_TIPS = {
    "lateral_raise": "双臂抬到与肩同高、肘和腕齐平，再放回身体两侧",
    "shoulder_press": "从耳边向上推到手臂伸直、手腕高过头顶，再放回耳边",
}


GUIDED_STAGES = (
    Stage("双臂自然下垂，保持不动", 8.0),
    Stage("双臂向两侧抬到水平，保持不动", 8.0),
    Stage("双臂举过头顶，保持不动", 8.0),
    Stage("双肘弯成 90 度，保持不动", 8.0),
    Stage("推肩起始：哑铃在耳边，保持不动", 8.0),
    Stage("推肩顶点：手臂向上伸直，保持不动", 8.0),
    Stage("做 3 次慢速侧平举（约 2 秒抬起、2 秒放下）", 22.0),
    Stage("做 3 次慢速推肩（约 2 秒推起、2 秒放下）", 22.0),
    Stage("做完了，可以按 q 退出", 5.0),
)
GATE_HOLD = 2.0
GATE_TITLE = "请就位：头、双肩、自然下垂的手臂都要在画面里，然后保持不动"


class Guide:
    """引导模式：先等人就位（姿态有效且双臂可见，持续 2 秒），再按顺序在画面底部提示每个动作。"""

    def __init__(self, stages: tuple[Stage, ...]) -> None:
        self.stages = stages
        self.index = -1  # -1 = 就位阶段
        self.stage_started = 0.0
        self.ok_since: float | None = None

    @property
    def finished(self) -> bool:
        return self.index >= len(self.stages)

    def update(self, frame, timestamp: float) -> list[str]:
        """返回这一帧要显示的提示；空列表表示全部做完了。"""
        if self.finished:
            return []
        if self.index < 0:
            ready = frame.pose_valid and frame.features.left.valid and frame.features.right.valid
            if not ready:
                self.ok_since = None
                return [GATE_TITLE, hint_for(frame) or "提示：请让双臂的肘和手腕都在画面里"]
            if self.ok_since is None:
                self.ok_since = timestamp
            waited = timestamp - self.ok_since
            if waited < GATE_HOLD:
                return [GATE_TITLE, f"很好，保持不动 {GATE_HOLD - waited:.1f} 秒"]
            self._advance(timestamp)
        stage = self.stages[self.index]
        elapsed = timestamp - self.stage_started
        if elapsed >= stage.seconds:
            self._advance(timestamp)
            if self.finished:
                return []
            stage, elapsed = self.stages[self.index], 0.0
        return [f"[{self.index + 1}/{len(self.stages)}]  {stage.label}", *([stage.tip] if stage.tip else []),
                f"剩余 {stage.seconds - elapsed:.0f} 秒"]

    def _advance(self, timestamp: float) -> None:
        self.index += 1
        self.stage_started = timestamp
        if not self.finished:
            print(f"STAGE {self.index + 1}/{len(self.stages)} at t={timestamp:.3f}: {self.stages[self.index].label}",
                  flush=True)


_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)
_fonts: dict[int, object] = {}


def _font(size: int):
    """找一个能显示中文的字体；找不到返回 None，文字退回到 OpenCV 自带的英文字体。"""
    if size not in _fonts:
        _fonts[size] = None
        for path in _FONT_CANDIDATES:
            if os.path.isfile(path):
                try:
                    _fonts[size] = ImageFont.truetype(path, size)
                    break
                except OSError:
                    continue
    return _fonts[size]


def _cv_scale(size: int) -> float:
    return size / 22.0  # OpenCV 自带字体在缩放 1.0 时字高约 22 像素


def text_width(text: str, size: int) -> int:
    font = _font(size)
    if font is None or text.isascii():
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, _cv_scale(size), 1)[0][0]
    box = font.getbbox(text)
    return box[2] - box[0]


def fit_size(text: str, max_width: int, size: int, minimum: int = 12) -> int:
    """文字太宽就缩小字号，直到放得下。"""
    while size > minimum and text_width(text, size) > max_width:
        size -= 1
    return size


def text_units(text: str) -> float:
    """一行字大概占多少个汉字的宽度。"""
    return sum(1.0 if ord(ch) > 0x2E7F else 0.55 for ch in text)


def wrap_text(text: str, max_units: float) -> list[str]:
    """太长的一行按宽度折成几行：中文按字断开，英文尽量按单词。"""
    if text_units(text) <= max_units:
        return [text]
    lines, current = [], ""
    for token in re.findall(r"[A-Za-z0-9_.:/]+\s*|.", text):
        if current and text_units(current + token) > max_units:
            lines.append(current.rstrip())
            current = token.lstrip()
        else:
            current += token
    return lines + ([current.rstrip()] if current.strip() else [])


_tile_cache: dict[tuple[str, int, tuple], np.ndarray] = {}


def _sprite(text: str, size: int, color) -> np.ndarray:
    """把一行中文渲染成带透明通道的小图。同样的文字反复出现（提示、状态）时直接复用。"""
    key = (text, size, tuple(int(v) for v in color))
    sprite = _tile_cache.get(key)
    if sprite is None:
        font = _font(size)
        box = font.getbbox(text)
        tile = Image.new("RGBA", (box[2] - box[0] + 6, box[3] - box[1] + 6), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((3 - box[0], 3 - box[1]), text, font=font, fill=(color[2], color[1], color[0], 255))
        if len(_tile_cache) > 600:
            _tile_cache.clear()
        sprite = _tile_cache[key] = np.asarray(tile, dtype=np.float32)
    return sprite


def put_text(image: np.ndarray, text: str, org, size: int, color) -> None:
    """在画面上写一行字，org 是左上角。纯英文数字走 OpenCV（快）；带中文的用 Pillow（cv2 画不了中文）。"""
    x, y = int(org[0]), int(org[1])
    if not text or _font(size) is None or text.isascii():
        cv2.putText(image, text, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, _cv_scale(size), color, 1, cv2.LINE_AA)
        return
    sprite = _sprite(text, size, color)
    height, width = image.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + sprite.shape[1]), min(height, y + sprite.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    patch = sprite[y0 - y:y0 - y + (y1 - y0), x0 - x:x0 - x + (x1 - x0)]
    alpha = patch[..., 3:4] / 255.0
    region = image[y0:y1, x0:x1].astype(np.float32)
    image[y0:y1, x0:x1] = np.clip(patch[..., :3] * alpha + region * (1.0 - alpha), 0, 255).astype(np.uint8)


def draw_banner(image: np.ndarray, lines: list[str]) -> None:
    """画面底部的提示条：引导模式下告诉用户现在该做什么。"""
    max_width = image.shape[1] - 24
    base = max(18, int(image.shape[1] / 26))
    sizes = [fit_size(line, max_width, base) for line in lines]
    heights = [size + 14 for size in sizes]
    top = max(0, image.shape[0] - sum(heights) - 18)
    shade = image.copy()
    cv2.rectangle(shade, (0, top), (image.shape[1], image.shape[0]), (10, 10, 12), -1)
    cv2.addWeighted(shade, 0.72, image, 0.28, 0, dst=image)
    y = top + 8
    for i, (line, size, height) in enumerate(zip(lines, sizes, heights)):
        x = max(10, (image.shape[1] - text_width(line, size)) // 2)
        put_text(image, line, (x, y), size, GREEN if i == 0 else WHITE)
        y += height


class CameraSource:
    """后台线程不停地读摄像头，只保留最新的一帧。

    处理速度跟不上摄像头时，旧帧直接被覆盖掉，链路里永远只有最新的一帧，不会越积越多。
    """

    def __init__(self, index: int, width: int, height: int) -> None:
        self._cap = None
        # 先试 MSMF：实测这台机器的摄像头用它能出 30fps，DSHOW 默认格式只有 15fps
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            self._cap = cv2.VideoCapture(index, backend)
            if self._cap.isOpened():
                break
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError(f"打不开 {index} 号摄像头（可能被其他程序占用，或编号不对）")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.captured = 0
        self._latest: tuple[np.ndarray, float] | None = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                # 这一帧实际到达的时间。用 perf_counter：这台机器上 monotonic 的分辨率只有约 15 毫秒
                self._latest = (frame, time.perf_counter())
                self.captured += 1

    def latest(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


class VideoSource:
    """拿一段录像当画面源：不开摄像头也能把整条链路跑一遍。时间戳用视频自带的帧时间。"""

    def __init__(self, path: str) -> None:
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"打不开视频 {path}")
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.captured = 0
        self._last_msec = -1.0

    def latest(self) -> tuple[np.ndarray, float] | None:
        ok, frame = self._cap.read()
        if not ok:
            return None
        self.captured += 1
        msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)
        if msec <= self._last_msec or msec <= 0:  # 有些编码不写帧时间，退回到按视频帧率估
            msec = self.captured * 1000.0 / (self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._last_msec = msec
        return frame, msec / 1000.0

    def close(self) -> None:
        self._cap.release()


class RecentMean:
    """最近 window 秒的平均值。"""

    def __init__(self, window: float = 1.0) -> None:
        self._window = window
        self._items: deque[tuple[float, float]] = deque()

    def add(self, timestamp: float, value: float) -> None:
        if not math.isfinite(value):
            return
        self._items.append((timestamp, value))
        while len(self._items) > 1 and timestamp - self._items[0][0] > self._window:
            self._items.popleft()

    def value(self) -> float:
        return float(np.mean([v for _, v in self._items])) if self._items else math.nan


class RunStats:
    def __init__(self) -> None:
        self.infer_ms: deque[float] = deque(maxlen=200)
        self.overlay_ms: deque[float] = deque(maxlen=200)  # 骨架 + 提示条
        self.panel_ms: deque[float] = deque(maxlen=200)  # 右侧数值面板
        self.show_ms: deque[float] = deque(maxlen=200)  # 窗口显示（不开窗口时是打印和存图）
        self.stamps: deque[float] = deque(maxlen=200)
        self.frame_gaps: deque[float] = deque(maxlen=200)
        self.reasons: Counter = Counter()
        self.subjects: set[int] = set()
        self.processed = 0
        self.valid = 0

    def add(self, frame, infer_ms: float) -> None:
        self.processed += 1
        self.valid += frame.pose_valid
        self.infer_ms.append(infer_ms)
        if self.stamps:
            self.frame_gaps.append(frame.timestamp - self.stamps[-1])
        self.stamps.append(frame.timestamp)
        self.reasons[frame.pose.reason.value] += 1
        self.subjects.add(frame.subject_id)

    @property
    def fps(self) -> float:
        return (len(self.stamps) - 1) / (self.stamps[-1] - self.stamps[0]) if len(self.stamps) > 1 else math.nan

    def infer_summary(self) -> tuple[float, float]:
        data = sorted(self.infer_ms)
        if not data:
            return math.nan, math.nan
        return float(np.median(data)), data[min(int(len(data) * 0.95), len(data) - 1)]

    def skipped_ratio(self, captured: int) -> float:
        return 1.0 - self.processed / captured if captured else 0.0


def fmt(value, digits: int = 1) -> str:
    return f"{value:.{digits}f}" if value is not None and math.isfinite(value) else "--"


def _median(values) -> float:
    return float(np.median(values)) if len(values) else math.nan


def panel_lines(frame, stats: RunStats, means: dict, mirror: bool, source_label: str, captured: int,
                paused: bool, counting: dict | None = None) -> list[str]:
    features, pose = frame.features, frame.pose
    median, p95 = stats.infer_summary()
    gaps = [g for g in stats.frame_gaps if g > 0]
    lines = [
        f"AI FITNESS MIRROR | feature check | {source_label}{' | PAUSED' if paused else ''}{' | mirrored' if mirror else ''}",
        f"loop {fmt(stats.fps)} fps | infer {fmt(median)} ms (p95 {fmt(p95)}) | frames skipped "
        f"{100 * stats.skipped_ratio(captured):.0f}%",
        f"POSE: {pose.reason.value}   subject #{frame.subject_id}"
        + (f"  conf {frame.subject.confidence:.2f}" if frame.subject is not None else ""),
        f"frame gap ms: last {fmt(1000 * gaps[-1]) if gaps else '--'}   min {fmt(1000 * min(gaps)) if gaps else '--'}   "
        f"max {fmt(1000 * max(gaps)) if gaps else '--'}",
    ]
    if pose.frame is not None:
        frame_body = pose.frame
        width, trunk = frame_body.shoulder_width, frame_body.trunk_length
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(frame_body.ey[1])))))
        source = "shoulder->hip" if frame_body.axis_source == "hips" else "shoulder line (seated)"
        lines.append(f"axes from {source} | shoulder {fmt(width):>6s} px ({fmt(means['frame.width'].value()):>6s})   "
                     f"trunk {fmt(trunk):>6s} px ({fmt(means['frame.trunk'].value()):>6s})   "
                     f"tilt {fmt(tilt):>4s} deg ({fmt(means['frame.tilt'].value()):>4s})")
    else:
        lines.append("body frame: --")
    lines += ["", f"{'':26s}{'LEFT':>24s}{'RIGHT':>24s}"]

    def cell(side: str, metric: str, key: str, digits: int, with_mean: bool) -> str:
        arm = getattr(features, side)
        if arm.reason != FeatureReason.OK:
            return f"-- ({arm.reason.value[:14]})"
        value = getattr(arm, metric)
        if not math.isfinite(value):
            return "-- (n/a)"
        text = f"{value:.{digits}f}"
        if with_mean:
            text += f" ({means[f'{side}.{key}'].value():.{digits}f})"
        return text

    for name, metric, key, digits, with_mean in ROWS:
        left = cell("left", metric, key, digits, with_mean)
        right = cell("right", metric, key, digits, with_mean)
        lines.append(f"{name:26s}{left:>24s}{right:>24s}")
    lines.append(f"{'head top height [sw]':26s}{fmt(features.head_top_height, 2):>24s}")
    hint = hint_for(frame)
    if hint:
        lines += wrap_text(hint, 26)
    if counting is not None:
        label = EXERCISE_LABELS.get(counting["exercise"], counting["exercise"])
        lines += ["", f"正在计数：{label}    已完成 {counting['rep_count']} 次",
                  f"左臂 {counting['left_state']}    右臂 {counting['right_state']}",
                  f"双侧 {counting['bilateral_state']}", f"结论 {counting['reason'] or '-'}",
                  f"左 {counting['left_reason']}    右 {counting['right_reason']}"]
    keys = "空格 停止计数" if counting is not None else "空格 暂停"
    lines += ["", f"括号里是最近 1 秒的平均", f"按键：q 退出  m 镜像  r 重置  p 打印  {keys}"]
    return lines


def draw_text(image: np.ndarray, lines: list[str], origin=(12, 12), color=WHITE,
              max_width: int | None = None) -> None:
    """信息面板：半透明底 + 逐行文字。字号按可用宽度缩放（默认最宽占画面的一半）。"""
    if not lines:
        return
    width = int(max_width or 0.46 * image.shape[1])
    per_unit = max(text_width(line, 100) / 100.0 for line in lines)  # 每个字号单位占多少像素
    size = int(max(11, min(22, width / per_unit)))
    height = size + 8
    x, y = origin
    x1, y1 = max(0, x - 8), max(0, y - 6)
    x2, y2 = min(image.shape[1], x + width + 12), min(image.shape[0], y + height * len(lines) + 10)
    if x2 > x1 and y2 > y1:
        shade = image.copy()
        cv2.rectangle(shade, (x1, y1), (x2, y2), (10, 10, 12), -1)
        cv2.addWeighted(shade, 0.74, image, 0.26, 0, dst=image)
    for i, line in enumerate(lines):
        line_size = size if line.isascii() else fit_size(line, width, size)
        put_text(image, line, (x, y + i * height + (size - line_size) // 2), line_size, color)


def _point(xy: np.ndarray) -> tuple[int, int]:
    return int(round(float(xy[0]))), int(round(float(xy[1])))


def _inside(image: np.ndarray, xy: np.ndarray) -> bool:
    return bool(np.isfinite(xy).all() and 0 <= xy[0] < image.shape[1] and 0 <= xy[1] < image.shape[0])


def draw_frame(image: np.ndarray, frame, mirror: bool, show_status: bool = True) -> np.ndarray:
    pose = frame.pose
    xy, visible = pose.keypoints_px, pose.visible
    thickness = max(1, round(image.shape[1] / 360))
    for a, b in BONES:
        if visible[a] and visible[b] and _inside(image, xy[a]) and _inside(image, xy[b]):
            cv2.line(image, _point(xy[a]), _point(xy[b]), GREEN, thickness, cv2.LINE_AA)
    for index in range(len(xy)):
        if _inside(image, xy[index]):
            cv2.circle(image, _point(xy[index]), thickness + 2, GREEN if visible[index] else RED, -1, cv2.LINE_AA)
    if pose.frame is not None:  # 人体局部坐标轴：横轴指向人体右侧，纵轴指向下方（坐姿时画成 1.2 个肩宽长）
        body = pose.frame
        origin = _point(body.shoulder_mid)
        across = _point(body.shoulder_mid + body.ex * body.shoulder_width * 0.6)
        axis_length = body.trunk_length if math.isfinite(body.trunk_length) else 1.2 * body.shoulder_width
        down = _point(body.shoulder_mid + body.ey * axis_length)
        cv2.arrowedLine(image, origin, across, ORANGE, thickness, cv2.LINE_AA, tipLength=0.14)
        cv2.arrowedLine(image, origin, down, ORANGE, thickness, cv2.LINE_AA, tipLength=0.09)

    display = cv2.flip(image, 1) if mirror else image
    for index, label in ARM_LABELS:  # 左右标记画在翻转之后，文字才是正的
        if visible[index] and _inside(image, xy[index]):
            x = display.shape[1] - xy[index, 0] if mirror else xy[index, 0]
            cv2.putText(display, label, (int(x) + 7, int(xy[index, 1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2,
                        cv2.LINE_AA)
    if not pose.valid and show_status:  # 引导模式下底部有提示条，不再重复
        draw_text(display, [f"姿态无效：{POSE_WORDS.get(pose.reason.value, pose.reason.value)}"],
                  origin=(12, display.shape[0] - 46), color=RED)
    return display


def compose(video: np.ndarray, lines: list[str]) -> np.ndarray:
    """把数值面板放到画面右侧单独一栏，不挡住镜面里的人。"""
    panel_width = int(video.shape[1] * 0.86)
    canvas = np.full((video.shape[0], video.shape[1] + panel_width, 3), (10, 10, 12), dtype=np.uint8)
    canvas[:, :video.shape[1]] = video
    draw_text(canvas, lines, origin=(video.shape[1] + 10, 22), max_width=panel_width - 16)
    return canvas


def draw_flash(image: np.ndarray, text: str) -> None:
    """计了一次：画面正中闪一下。"""
    size = fit_size(text, image.shape[1] - 60, int(image.shape[1] / 8))
    width = text_width(text, size)
    x, y = (image.shape[1] - width) // 2, image.shape[0] // 2 - size // 2
    shade = image.copy()
    cv2.rectangle(shade, (x - 30, y - 20), (x + width + 30, y + size + 28), (10, 10, 12), -1)
    cv2.addWeighted(shade, 0.6, image, 0.4, 0, dst=image)
    put_text(image, text, (x, y), size, GREEN)


def _imwrite(path: Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(".png", image)  # cv2.imwrite 处理不了带中文的路径，改用编码后写文件
    if ok:
        path.write_bytes(buffer.tobytes())


def summary_lines(stats: RunStats, source, writer, wall_seconds: float) -> list[str]:
    median, p95 = stats.infer_summary()
    reasons = ", ".join(f"{reason} {count}" for reason, count in stats.reasons.most_common())
    lines = [
        f"processed {stats.processed} frames in {wall_seconds:.1f} s",
        f"processing rate {stats.processed / max(wall_seconds, 1e-6):.1f} fps | inference median {fmt(median)} ms, "
        f"p95 {fmt(p95)} ms",
        "per frame: inference {} ms | skeleton+banner {} ms | panel {} ms | window {} ms".format(
            *(_median(values) for values in (stats.infer_ms, stats.overlay_ms, stats.panel_ms, stats.show_ms))),
        f"camera delivered {source.captured / max(wall_seconds, 1e-6):.1f} fps",
        f"frames skipped (a newer one arrived while busy) {100 * stats.skipped_ratio(source.captured):.1f}%",
        f"pose valid {100 * stats.valid / max(stats.processed, 1):.1f}% | reasons: {reasons or 'none'}",
        f"subject ids seen: {sorted(stats.subjects) or 'none'}",
    ]
    if writer is not None:
        lines.append(f"recording saved: {writer.path} ({writer.frames} frames) - replay it with tools/replay.py")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=None, help="摄像头编号，默认 0")
    source.add_argument("--source", help="不打开摄像头，改用一段视频文件")
    parser.add_argument("--width", type=int, default=640)  # 640x480：模型输入本来就是 640，画面小反而处理更快
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--no-mirror", action="store_true", help="不镜像显示")
    parser.add_argument("--headless", action="store_true", help="不开窗口，数值打印到控制台")
    parser.add_argument("--guided", action="store_true",
                        help="引导模式：先等你就位，再按画面底部的提示依次做动作，做完自动结束")
    parser.add_argument("--exercise", choices=sorted(RECOGNIZERS),
                        help="同时运行动作识别：按空格开始 / 停止自动计数")
    parser.add_argument("--guided-reps", action="store_true",
                        help="引导计数（要和 --exercise 一起用）：先就位，然后自动开始计数，按提示做动作")
    parser.add_argument("--limit-seconds", type=float, default=0.0, help="处理够这么多秒就退出（0 = 一直运行）")
    parser.add_argument("--snapshot-dir", help="每隔几秒存一张画面到这个目录（开不开窗口都可以）")
    parser.add_argument("--snapshot-every", type=float, default=3.0, help="存画面的间隔（秒）")
    parser.add_argument("--record", help="把关键点时间序列录制成 JSONL")
    parser.add_argument("--params", help="参数文件（默认 backend/params.json）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.guided_reps and not args.exercise:
        print("error: --guided-reps needs --exercise")
        return 2
    config = load_config(Path(args.params)) if args.params else load_config()
    window_name = "AI Fitness Mirror - feature check"

    estimator = PoseEstimator(config.pose)
    print(f"model ready on {estimator.device} (warm-up {1000 * estimator.warmup():.0f} ms)", flush=True)

    if args.source:
        source = VideoSource(args.source)
        mirror, source_label = False, Path(args.source).name
    else:
        camera_index = 0 if args.camera is None else args.camera
        try:
            source = CameraSource(camera_index, args.width, args.height)
        except RuntimeError as exc:
            print(f"error: {exc}")
            return 2
        mirror, source_label = not args.no_mirror, f"camera {camera_index}"
    print(f"source: {source.width}x{source.height}", flush=True)

    pipeline = PosePipeline(config)
    stats = RunStats()
    means: dict = defaultdict(lambda: RecentMean(1.0))
    writer = None
    if args.record:
        writer = RecordingWriter(args.record, make_header(source.width, source.height, config, {"tool": "feature_debug"}))
        print(f"recording -> {writer.path}", flush=True)
    if args.snapshot_dir:
        Path(args.snapshot_dir).mkdir(parents=True, exist_ok=True)
    guide = None
    if args.guided:
        guide = Guide(GUIDED_STAGES)
    elif args.guided_reps:
        label = EXERCISE_LABELS.get(args.exercise, args.exercise)
        guide = Guide((Stage(f"已开始计数：按自己的节奏做 5 次{label}", 55.0, REPS_TIPS.get(args.exercise, "")),
                       Stage("做完了，可以按 q 退出", 5.0)))
    if guide is not None:
        print("guided mode: get in position first, then follow the banner at the bottom of the window", flush=True)
    manager = ExerciseManager(config) if args.exercise else None
    counting = False
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        zoom = 1.25 if source.width <= 640 else 1.0  # 小画面把窗口放大，字才看得清
        cv2.resizeWindow(window_name, int((source.width + int(source.width * 0.86)) * zoom),
                         int(source.height * zoom))

    paused = False
    frame = display = None
    last_timestamp = None
    flash_text, flash_until = "", -1.0
    snapshot_at, last_print = -1e9, 0.0
    loop_started = time.perf_counter()
    try:
        while True:
            key = (cv2.waitKey(1) & 0xFF) if not args.headless else 255
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirror = not mirror
                display = None
            elif key == ord("r"):
                pipeline.reset()
            elif key == ord("p") and frame is not None:
                print("\n".join(panel_lines(frame, stats, means, mirror, source_label, source.captured, paused,
                                           counting=manager.state() if counting else None)), flush=True)
            elif key == ord(" ") and manager is not None:
                counting = not counting
                if counting:
                    manager.start_exercise(args.exercise)
                    print("counting started", flush=True)
                else:
                    print(f"counting stopped: {manager.stop()['rep_count']} reps", flush=True)
            elif key == ord(" "):
                paused = not paused
            if not args.headless and cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            at_limit = args.limit_seconds > 0 and (time.perf_counter() - loop_started) >= args.limit_seconds

            current = source.latest()
            if current is None:
                if isinstance(source, VideoSource):
                    print("end of video")
                    break
                if at_limit:
                    break
                time.sleep(0.003)
                continue
            image, timestamp = current
            if timestamp == last_timestamp:  # 摄像头还没出新一帧：同一帧不重复处理
                if display is not None and not args.headless:
                    cv2.imshow(window_name, display)
                if at_limit:
                    break
                time.sleep(0.002)
                continue
            if paused:
                if display is not None and not args.headless:
                    cv2.imshow(window_name, display)
                continue

            last_timestamp = timestamp
            infer_start = time.perf_counter()
            detections = estimator.infer(image)
            infer_ms = 1000.0 * (time.perf_counter() - infer_start)
            frame = pipeline.process(detections, timestamp, image.shape[0], image.shape[1])
            stats.add(frame, infer_ms)
            for side in SIDES:
                arm = getattr(frame.features, side)
                if arm.valid:
                    for key, metric in MEAN_METRICS:
                        means[f"{side}.{key}"].add(timestamp, getattr(arm, metric))
            if frame.pose.frame is not None:
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(frame.pose.frame.ey[1])))))
                means["frame.width"].add(timestamp, frame.pose.frame.shoulder_width)
                means["frame.trunk"].add(timestamp, frame.pose.frame.trunk_length)
                means["frame.tilt"].add(timestamp, tilt)
            if writer is not None:
                writer.write(frame.pose, frame.subject_id, frame.subject.confidence if frame.subject else None)

            for event in (manager.process(frame.features) if counting else []):
                print(f"REP {event.rep_count} at t={timestamp:.3f} (duration {event.end_ts - event.start_ts:.2f} s)",
                      flush=True)
                flash_text, flash_until = f"第 {event.rep_count} 次", timestamp + 1.2
            lines = panel_lines(frame, stats, means, mirror, source_label, source.captured, paused,
                                counting=manager.state() if counting else None)
            draw_start = time.perf_counter()
            display = draw_frame(image.copy(), frame, mirror, show_status=guide is None)
            if timestamp < flash_until:
                draw_flash(display, flash_text)
            if guide is not None:
                if args.guided_reps and guide.index == 0 and not counting:
                    counting = True
                    manager.start_exercise(args.exercise)
                    print("counting started", flush=True)
                banner = guide.update(frame, timestamp)
                if not banner:
                    print("guided sequence finished", flush=True)
                    break
                draw_banner(display, banner)
            stats.overlay_ms.append(1000.0 * (time.perf_counter() - draw_start))
            panel_start = time.perf_counter()
            display = compose(display, lines)
            stats.panel_ms.append(1000.0 * (time.perf_counter() - panel_start))
            show_start = time.perf_counter()
            if args.snapshot_dir and timestamp - snapshot_at >= args.snapshot_every:
                _imwrite(Path(args.snapshot_dir) / f"snapshot_{int(timestamp * 1000):08d}.png", display)
                snapshot_at = timestamp
            now = time.perf_counter()
            if args.headless:
                if now - last_print >= 0.5:
                    print("\n".join(lines), flush=True)
                    last_print = now
            else:
                cv2.imshow(window_name, display)
            stats.show_ms.append(1000.0 * (time.perf_counter() - show_start))
            if isinstance(source, VideoSource) and args.limit_seconds > 0 and timestamp >= args.limit_seconds:
                break
            if at_limit:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        final_reps = manager.stop()["rep_count"] if manager is not None and counting else 0
        if writer is not None:
            writer.close()
        if not args.headless:
            cv2.destroyAllWindows()

    summary = summary_lines(stats, source, writer, time.perf_counter() - loop_started)
    if manager is not None:
        summary.append(f"reps counted this run: {final_reps}")
    print("\n".join(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
