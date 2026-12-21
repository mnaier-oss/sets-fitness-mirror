"""端到端诊断：把每一帧在链路各个环节的情况写成本地日志，事后用它判断一次动作是在哪一步丢的。

只负责「看」：不参与任何判断；写不下去就安静地停掉，绝不让计数受影响。
日志里只有数值（检测框、置信度、关键点坐标、特征、状态机阶段），不含任何画面。
每帧一行 JSON，放在 backend/logs/trace_<时间>_<会话>.jsonl。环境变量 MIRROR_TRACE=1 可开启，默认关闭。
旧日志会自动删：最多留 30 份、只留 7 天。
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

LOG_DIR = Path(__file__).resolve().parent / "logs"
MAX_FILES = 30         # 最多保留这么多份诊断日志，超出的删最旧的
MAX_LINES = 90_000     # 一份日志最多记这么多行（15 帧/秒约 100 分钟），防止一直开着把磁盘写满
KEEP_DAYS = 7          # 日志只留这么多天。每次新建日志时把过期的删掉，用过的数据不长期占着硬盘

log = logging.getLogger("mirror.diagnostics")


def _clean(value: Any) -> Any:
    """NaN / inf 换成 None，浮点数统一保留 4 位小数。"""
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


class TraceRecorder:
    """一次连接对应一份诊断日志。"""

    def __init__(self, session_id: str, enabled: bool | None = None, directory: Path = LOG_DIR) -> None:
        self.enabled = (os.environ.get("MIRROR_TRACE", "0") == "1") if enabled is None else enabled
        self.path: Path | None = None
        self._file = None
        self._lines = 0
        if not self.enabled:
            return
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"trace_{time.strftime('%Y%m%d-%H%M%S')}_{session_id}.jsonl"
            self._file = self.path.open("a", encoding="utf-8")
            logs = sorted(directory.glob("trace_*.jsonl"))  # 文件名以时间开头，从旧到新
            cutoff = time.strftime("%Y%m%d", time.localtime(time.time() - KEEP_DAYS * 86400))  # 这天之前的都过期
            for index, old in enumerate(logs):  # 文件名开头是日期（trace_20261205-141204_…）
                if index < len(logs) - MAX_FILES or old.name[6:14] < cutoff:  # 超出份数上限的，和过了保留期的
                    old.unlink(missing_ok=True)
        except OSError:
            log.warning("诊断日志打不开，这次连接不记录", exc_info=True)
            self.enabled = False

    def write(self, record: dict[str, Any]) -> None:
        """写一行。任何失败都只是停掉记录，不往外抛。"""
        if not self.enabled or self._file is None:
            return
        self._lines += 1
        try:
            self._file.write(json.dumps(_clean(record), ensure_ascii=False, separators=(",", ":")) + "\n")
            self._file.flush()
            if self._lines >= MAX_LINES:
                self.close()
        except Exception:
            log.warning("诊断日志写不下去，停止记录", exc_info=True)
            self.close()

    def close(self) -> None:
        self.enabled = False
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None


def frame_record(packet, received_at: float, infer_ms: float, detections: list, frame, events: list,
                 machine: dict | None, state: str) -> dict[str, Any]:
    """把一帧在各个环节的情况收进一个字典。

    packet / received_at：帧头里的编号和抓帧时间、后端收到它的时刻（用来算传输延迟和帧间隔）
    detections：模型这一帧找到的所有人，按置信度从高到低；frame.subject 是其中被选中的那个
    frame：人体坐标和运动特征；machine：状态机当前所处阶段（没在计数时是 None）；events：这一帧产生的计数事件
    """
    subject = frame.subject
    pose = frame.pose
    return {
        "type": "frame", "wall": time.time(),
        "frame_id": packet.frame_id, "capture_ts": packet.capture_ts, "recv": received_at,
        "infer_ms": infer_ms, "state": state,
        "detections": [[d.confidence, *d.bbox] for d in detections],
        "selected": next((i for i, d in enumerate(detections) if d is subject), -1),
        "subject_id": frame.subject_id,
        "keypoints": None if subject is None else subject.keypoints[:, :2].tolist(),
        "pose": {"valid": pose.valid, "reason": pose.reason.value,
                 "keypoint_conf": pose.confidence.tolist()},
        "features": {"left": frame.features.left.to_dict(), "right": frame.features.right.to_dict(),
                     "ear_height": frame.features.ear_height, "head_top_height": frame.features.head_top_height},
        "machine": machine,
        "events": [event.to_dict() for event in events],
    }
