"""第二层：人体局部坐标 → 运动特征。两个动作共用这一层，各自的识别器不重复算这些。

特征定义（都基于归一化坐标 u、v，单位是肩宽）：
- elbow_angle      肘关节角，180° 表示伸直
- raise_angle      上臂抬举角：以躯干向下方向为 0°，向身体侧面展开为 90°，举过头顶趋近 180°；向身体内侧为负
- elevation_angle  上臂与躯干向下方向的夹角，不分内外，0°~180°
- wrist_height     手腕相对肩线的高度，越高越大
- wrist_outward    手腕在自己的肩膀外侧多远，向外为正
速度一律用真实时间戳算，不假定固定帧率。

抬举角和高度都来自二维投影，只适用于摄像头正对人体的第一阶段方案，不能当成真实三维角度。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from pose_processor import (
    LEFT_EAR, LEFT_ELBOW, LEFT_SHOULDER, LEFT_WRIST, NOSE, RIGHT_EAR, RIGHT_ELBOW, RIGHT_SHOULDER,
    RIGHT_WRIST, PoseFrame,
)

SIDES = ("left", "right")
# 让「向身体外侧」在左右两侧都是正值。横轴指向人体右侧，所以左臂取 -1、右臂取 +1
SIDE_SIGN = {"left": -1.0, "right": 1.0}
SIDE_KEYPOINTS = {"left": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
                  "right": (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)}
SHOULDER_U = {"left": -0.5, "right": 0.5}  # 归一化后，左右肩分别在 u = -0.5 和 +0.5


class FeatureReason(str, Enum):
    OK = "OK"
    POSE_INVALID = "POSE_INVALID"  # 人体坐标系不可靠，整帧的特征都不能用
    ELBOW_NOT_VISIBLE = "ELBOW_NOT_VISIBLE"
    WRIST_NOT_VISIBLE = "WRIST_NOT_VISIBLE"
    UPPER_ARM_FORESHORTENED = "UPPER_ARM_FORESHORTENED"  # 上臂正对镜头，投影太短，角度不可信


def wrap180(degrees: float) -> float:
    """把角度差折回 (-180, 180]，避免举过头顶时从 +180 跳到 -180。"""
    return (degrees + 180.0) % 360.0 - 180.0


def joint_angle_deg(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float:
    """以 vertex 为顶点的夹角（度）。"""
    v1 = a - vertex
    v2 = c - vertex
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return math.nan
    cos = float(np.clip(v1 @ v2 / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos))


class ScalarEma:
    """按时间常数平滑的标量 EMA。

    alpha = dt / (tau + dt) 是一阶低通的精确离散化：对匀速变化的滞后恒等于 tau，和帧率、帧间隔是否均匀无关。
    """

    def __init__(self, alpha: float, reference_dt: float) -> None:
        self._tau = reference_dt * (1.0 - alpha) / alpha
        self._value: float | None = None

    def reset(self) -> None:
        self._value = None

    def update(self, value: float, dt: float) -> float:
        if math.isnan(value):
            self._value = None
            return value
        if self._value is None:
            self._value = value
        else:
            self._value += dt / (self._tau + dt) * (value - self._value)
        return self._value


@dataclass
class ArmFeatures:
    side: str
    valid: bool
    reason: FeatureReason
    elbow_angle: float
    elbow_valid: bool
    raise_angle: float
    elevation_angle: float
    elbow_height: float  # 肘相对肩线的高度
    wrist_height: float
    wrist_outward: float
    wrist_abduction: float
    upper_arm_ratio: float
    forearm_ratio: float
    raise_velocity: float
    wrist_height_velocity: float
    elbow_velocity: float

    @classmethod
    def invalid(cls, side: str, reason: FeatureReason) -> "ArmFeatures":
        nan = math.nan
        return cls(side, False, reason, nan, False, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason.value,
            "raise_angle": _round(self.raise_angle),
            "elevation_angle": _round(self.elevation_angle),
            "elbow_angle": _round(self.elbow_angle),
            "elbow_height": _round(self.elbow_height),
            "wrist_height": _round(self.wrist_height),
            "wrist_outward": _round(self.wrist_outward),
            "raise_velocity": _round(self.raise_velocity),
            "wrist_height_velocity": _round(self.wrist_height_velocity),
            "elbow_velocity": _round(self.elbow_velocity),
        }


def _round(value: float) -> float | None:
    return None if math.isnan(value) else round(value, 3)


@dataclass
class FeatureFrame:
    timestamp: float
    pose_valid: bool
    pose_reason: str
    left: ArmFeatures
    right: ArmFeatures
    head_top_height: float | None  # 用耳朵或鼻子粗估的头顶高度；都看不见时为 None
    ear_height: float | None = None  # 耳朵相对肩线的高度（取看得见的耳朵里最高的）；看不见时为 None

    @property
    def arms(self) -> dict[str, ArmFeatures]:
        return {"left": self.left, "right": self.right}


class FeatureExtractor:
    """局部坐标 → 运动特征。有状态：保留上一帧的特征用来算速度。只能在一个线程里用。"""

    def __init__(self, config) -> None:
        self._cfg = config.features
        self._prev_ts: float | None = None
        self._prev: dict[str, ArmFeatures] = {}
        self._vel = {side: {"raise": ScalarEma(config.features.velocity_ema_alpha, config.features.velocity_reference_dt),
                            "height": ScalarEma(config.features.velocity_ema_alpha, config.features.velocity_reference_dt),
                            "elbow": ScalarEma(config.features.velocity_ema_alpha, config.features.velocity_reference_dt)}
                     for side in SIDES}

    def reset(self) -> None:
        self._prev_ts = None
        self._prev = {}
        for emas in self._vel.values():
            for ema in emas.values():
                ema.reset()

    def update(self, pose: PoseFrame) -> FeatureFrame:
        if not pose.valid:
            # 失效的帧不产生新特征，也不留作速度基准
            if self._prev_ts is not None:
                self.reset()
            invalid_left = ArmFeatures.invalid("left", FeatureReason.POSE_INVALID)
            invalid_right = ArmFeatures.invalid("right", FeatureReason.POSE_INVALID)
            return FeatureFrame(pose.timestamp, False, pose.reason.value, invalid_left, invalid_right, None)

        dt = None
        if self._prev_ts is not None:
            gap = pose.timestamp - self._prev_ts
            if 0.0 < gap <= self._cfg.max_velocity_dt:
                dt = gap
        arms = {side: self._arm(side, pose.local, pose.visible, dt) for side in SIDES}
        self._prev = arms
        self._prev_ts = pose.timestamp
        return FeatureFrame(pose.timestamp, True, pose.reason.value, arms["left"], arms["right"],
                            self._head_top_height(pose.local, pose.visible),
                            self._highest(pose.local, pose.visible, (LEFT_EAR, RIGHT_EAR)))

    def _arm(self, side: str, local: np.ndarray, visible: np.ndarray, dt: float | None) -> ArmFeatures:
        s_i, e_i, w_i = SIDE_KEYPOINTS[side]
        if not visible[e_i]:
            return self._drop_velocity(side, ArmFeatures.invalid(side, FeatureReason.ELBOW_NOT_VISIBLE))
        if not visible[w_i]:
            return self._drop_velocity(side, ArmFeatures.invalid(side, FeatureReason.WRIST_NOT_VISIBLE))

        shoulder, elbow, wrist = local[s_i], local[e_i], local[w_i]
        upper = elbow - shoulder
        fore = wrist - elbow
        upper_len = float(np.linalg.norm(upper))
        fore_len = float(np.linalg.norm(fore))
        if upper_len < self._cfg.min_upper_arm_ratio:
            return self._drop_velocity(side, ArmFeatures.invalid(side, FeatureReason.UPPER_ARM_FORESHORTENED))

        sign = SIDE_SIGN[side]
        raise_angle = math.degrees(math.atan2(sign * upper[0], upper[1]))
        elevation = math.degrees(math.atan2(abs(upper[0]), upper[1]))
        elbow_valid = fore_len >= self._cfg.min_forearm_ratio
        elbow_angle = joint_angle_deg(shoulder, elbow, wrist) if elbow_valid else math.nan

        prev = self._prev.get(side)
        previous_ok = prev is not None and prev.valid
        raise_v = height_v = elbow_v = math.nan
        if dt is not None and previous_ok:
            raise_v = self._vel[side]["raise"].update(wrap180(raise_angle - prev.raise_angle) / dt, dt)
            # 单位是「肩宽 / 秒」：这一帧的手腕高度减上一帧的，再除以时间间隔（不能用每帧的变化量代替）
            height_v = self._vel[side]["height"].update((-float(wrist[1]) - prev.wrist_height) / dt, dt)
            if elbow_valid and prev.elbow_valid:
                elbow_v = self._vel[side]["elbow"].update(wrap180(elbow_angle - prev.elbow_angle) / dt, dt)
            else:
                self._vel[side]["elbow"].reset()

        return ArmFeatures(
            side, True, FeatureReason.OK, elbow_angle, elbow_valid, raise_angle, elevation, -float(elbow[1]),
            -float(wrist[1]), sign * float(wrist[0]) - SHOULDER_U[side] * sign, abs(float(wrist[0])),
            upper_len, fore_len, raise_v, height_v, elbow_v,
        )

    def _drop_velocity(self, side: str, features: ArmFeatures) -> ArmFeatures:
        """这一侧断了：速度滤波清零，下一帧重新起步，不拿缺失的特征算速度。"""
        for ema in self._vel[side].values():
            ema.reset()
        return features

    def _highest(self, local: np.ndarray, visible: np.ndarray, indices) -> float | None:
        """这几个关键点里最高的那个相对肩线的高度；都看不见时为 None。"""
        heights = [-float(local[i][1]) for i in indices if visible[i]]
        return max(heights) if heights else None

    def _head_top_height(self, local: np.ndarray, visible: np.ndarray) -> float | None:
        """COCO 没有头顶关键点。用耳朵和鼻子里最高的那个，再加头顶到耳朵的大致距离。只是粗略参考。"""
        best = self._highest(local, visible, (LEFT_EAR, RIGHT_EAR, NOSE))
        return None if best is None else best + self._cfg.head_top_above_ear
