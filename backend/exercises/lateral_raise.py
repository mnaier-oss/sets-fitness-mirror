"""哑铃侧平举（Dumbbell Lateral Raise）。

动作语义：上臂从身体两侧向上展开，手腕抬到肩部高度，再回落到起始位置。
顶峰按动作本身的定义判定，三个条件互相印证（也都是相对人体自己的坐标）：
- 手腕到达肩部高度（相对肩线不低于 -0.35 个肩宽）
- 肘和腕在同一水平面（高度差不超过 0.30 个肩宽）
- 在身体外侧、上臂接近水平（是向侧面展开，不是往前举）
肘角只在可信时做一个合理性检查。不为了迁就不规范的实测动作而放宽：抬不到肩部高度的，不算一次完整的侧平举。
"""
from __future__ import annotations

from exercise_features import ArmFeatures, FeatureFrame
from exercises.base import ExerciseRecognizer, ExerciseRules


class LateralRaiseRules(ExerciseRules):
    rising_name = "LIFTING"

    def __init__(self, config, side: str) -> None:
        self._cfg = config

    def in_bottom(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        return arm.raise_angle <= self._cfg.return_angle

    def left_bottom(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        return arm.raise_angle >= self._cfg.start_angle

    def is_rising(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        return arm.raise_velocity >= self._cfg.rise_velocity

    def in_top(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        cfg = self._cfg
        elbow_ok = not arm.elbow_valid or arm.elbow_angle >= cfg.min_elbow_angle  # 肘角不可信时不拿它卡人
        wrist_at_shoulder = cfg.top_wrist_height_min <= arm.wrist_height <= cfg.top_wrist_height_max
        elbow_wrist_level = abs(arm.wrist_height - arm.elbow_height) <= cfg.top_elbow_wrist_level
        return (arm.raise_angle >= cfg.top_angle and wrist_at_shoulder and elbow_wrist_level
                and arm.wrist_outward >= cfg.top_min_wrist_outward and elbow_ok)

    def left_top(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        return arm.raise_angle < self._cfg.top_exit_angle

    def measure(self, arm: ArmFeatures) -> float:
        return arm.raise_angle


class LateralRaiseRecognizer(ExerciseRecognizer):
    name = "lateral_raise"

    def make_rules(self, side: str) -> ExerciseRules:
        return LateralRaiseRules(self._config.lateral_raise, side)
