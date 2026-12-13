"""浏览器 → 后端的图像帧格式。

WebSocket 的二进制消息 = 13 字节帧头 + JPEG 数据：

    字段                  长度      类型     说明
    protocol_version      1 字节    uint8    当前为 1
    frame_id              4 字节    uint32   大端序，浏览器逐帧加一
    capture_timestamp_ms  8 字节    float64  大端序，浏览器 performance.now() 的毫秒数（抓帧那一刻）
    jpeg                  其余部分  bytes

时间戳来自浏览器自己的单调时钟。后端把它换算成秒，只用于动作算法里的时间计算，
不和 Python 的系统时钟混用，也不给丢掉的帧补造时间。
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

PROTOCOL_VERSION = 1
HEADER_SIZE = 13
_HEADER = struct.Struct(">BId")  # 大端序：版本、帧号、抓帧时间戳
MAX_FRAME_BYTES = 4 * 1024 * 1024  # 单帧上限，超出直接拒绝（640x480 的 JPEG 通常只有几十 KB）
MAX_TIMESTAMP_MS = 1e12  # 时间戳合理性上限（约三万年），用来挡住 NaN、inf 和乱填的值


class FrameProtocolError(ValueError):
    """帧格式不对。"""


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    capture_ts: float  # 抓帧时间戳，单位秒（由毫秒换算）
    jpeg: bytes

    @property
    def capture_ms(self) -> float:
        return self.capture_ts * 1000.0


def encode_frame(frame_id: int, capture_timestamp_ms: float, jpeg: bytes) -> bytes:
    """按协议拼出一帧。浏览器端有一段逐字节等价的实现（mirror.js）。"""
    if not 0 <= frame_id < 2 ** 32:
        raise FrameProtocolError(f"frame_id 超出 uint32 范围：{frame_id}")
    return _HEADER.pack(PROTOCOL_VERSION, frame_id, float(capture_timestamp_ms)) + jpeg


def decode_frame(data: bytes) -> FramePacket:
    if len(data) < HEADER_SIZE + 2:
        raise FrameProtocolError(f"帧太短：{len(data)} 字节")
    if len(data) > MAX_FRAME_BYTES:
        raise FrameProtocolError(f"帧太大：{len(data)} 字节")
    version, frame_id, capture_ms = _HEADER.unpack_from(data, 0)
    if version != PROTOCOL_VERSION:
        raise FrameProtocolError(f"协议版本不一致：收到 {version}，本后端支持 {PROTOCOL_VERSION}")
    if not math.isfinite(capture_ms) or capture_ms < 0 or capture_ms > MAX_TIMESTAMP_MS:
        raise FrameProtocolError(f"抓帧时间戳不合法：{capture_ms}")
    jpeg = bytes(data[HEADER_SIZE:])
    if jpeg[:2] != b"\xff\xd8":  # JPEG 都以 FFD8 开头；空数据或别的格式在这里就被挡住
        raise FrameProtocolError("图像数据不是 JPEG")
    return FramePacket(frame_id, capture_ms / 1000.0, jpeg)


class FrameSequence:
    """逐帧检查编号和时间戳是否严格递增。不递增的帧由调用方丢弃并报告。"""

    def __init__(self) -> None:
        self.last_frame_id: int | None = None
        self.last_capture_ts: float | None = None
        self.repeated_ids = 0
        self.non_monotonic_ts = 0

    def reset(self) -> None:
        self.last_frame_id = None
        self.last_capture_ts = None

    def check(self, frame_id: int, capture_ts: float) -> str | None:
        """没问题返回 None；否则返回问题代码，并且不更新「上一帧」。"""
        problem = None
        if self.last_frame_id is not None and frame_id <= self.last_frame_id:
            problem = "frame_id_not_increasing"
            self.repeated_ids += 1
        elif self.last_capture_ts is not None and capture_ts <= self.last_capture_ts:
            problem = "timestamp_not_monotonic"
            self.non_monotonic_ts += 1
        if problem is None:
            self.last_frame_id = frame_id
            self.last_capture_ts = capture_ts
        return problem
