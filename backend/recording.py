"""关键点时间序列的录制与读取。

录制的内容足够把一次真实的识别过程原样重跑一遍：关键点坐标、置信度、真实时间戳、主体 ID，
以及人体局部坐标系（肩中点、髋中点、两个轴、肩宽、躯干长）和画面尺寸。
之后不管算法或参数怎么改，都能拿同一份录制重新跑，分析那一次的误计和漏计，不用再做一遍动作。

格式是 JSON Lines：第一行是 header，之后每行一帧。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import config_to_dict
from pose_processor import NUM_KEYPOINTS, PoseFrame, PoseReason

FORMAT_VERSION = 1
KEYPOINT_DIGITS = 4  # 录制文件里像素坐标的小数位。多留几位，回放才能精确复现


def make_header(image_width: int, image_height: int, config, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    header = {
        "type": "header",
        "format": "fitness-mirror-keypoints",
        "version": FORMAT_VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image": {"width": int(image_width), "height": int(image_height)},
        "pose_config": config_to_dict(config)["pose"],  # 录制时生效的姿态参数：回放时用它核对参数有没有变
        "keypoint_order": "COCO-17",
        "timestamp": "t 是算法使用的单调时钟（秒），只保证同一份录制内可比；wall 是对应的 Unix 时间",
    }
    if extra:
        header.update(extra)
    return header


def frame_record(pose: PoseFrame, subject_id: int, subject_confidence: float | None) -> dict[str, Any]:
    record = {
        "t": round(pose.timestamp, 6),
        "wall": round(time.time(), 3),
        "subject_id": int(subject_id),
        "subject_confidence": None if subject_confidence is None else round(float(subject_confidence), 4),
    }
    record.update(pose.to_dict(keypoint_digits=KEYPOINT_DIGITS))
    if pose.reason is PoseReason.NO_PERSON:
        record["keypoints"] = None
    return record


class RecordingWriter:
    def __init__(self, path: str | Path, header: dict[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")
        self._file.write(json.dumps(header, ensure_ascii=False) + "\n")
        self.frames = 0

    def write(self, pose: PoseFrame, subject_id: int, subject_confidence: float | None) -> None:
        # allow_nan=False：万一有 NaN 漏进来就直接报错，不让它写出一个浏览器打不开的文件
        self._file.write(json.dumps(frame_record(pose, subject_id, subject_confidence), allow_nan=False) + "\n")
        self.frames += 1

    def close(self) -> None:
        self._file.close()


def read_recording(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """读出 header 和全部帧记录。"""
    header: dict[str, Any] | None = None
    frames: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if header is None:
                header = record
            else:
                frames.append(record)
    if header is None or header.get("type") != "header":
        raise ValueError(f"{path} 不是关键点录制文件（缺少 header 行）")
    return header, frames


def record_to_keypoints(record: dict[str, Any]) -> np.ndarray | None:
    """帧记录里的关键点 → (17, 3) 数组。没有检测到人时返回 None，坐标缺失的位置是 NaN。"""
    keypoints = record.get("keypoints")
    if not keypoints:
        return None
    array = np.array([[np.nan if v is None else float(v) for v in point] for point in keypoints], dtype=float)
    return array.reshape(NUM_KEYPOINTS, 3)
