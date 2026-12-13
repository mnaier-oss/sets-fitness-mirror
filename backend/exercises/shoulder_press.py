"""哑铃推肩（Dumbbell Shoulder Press）。

动作语义：手腕从肩膀附近（肘弯着）向上推，推过头顶、肘伸直，再回落到肩膀附近。
按手腕相对自己肩膀的位置来定义，顶峰用动作本身的硬约束判定：
- 手腕高度高过耳朵（推过头顶）
- 肘的高度至少到肩线
- 肘伸直（肘角够大），而且肘角必须可信（前臂不能正对镜头）
- 手腕在肩膀上方附近，没有甩到很远的外侧
底部：手腕在肩旁、肘弯着。不要求手腕一定低于肩线，不同人的起始姿势略有差别。
肘角在这里是核心条件（推肩的本质就是肘由屈到伸），所以不用侧平举那套「不可信就放过」。
"""
from __future__ import annotations

from exercise_features import ArmFeatures, FeatureFrame
from exercises.base import ExerciseRecognizer, ExerciseRules


class ShoulderPressRules(ExerciseRules):
    rising_name = "PRESSING"

    def __init__(self, config, side: str) -> None:
        self._cfg = config.shoulder_press
        self._features = config.features

    def _ear_reference(self, frame: FeatureFrame) -> float:
        """耳朵相对肩线的高度。耳朵看不见时，用鼻子估的头顶反推；再不行用人体比例的默认值。"""
        if frame.ear_height is not None:
            return frame.ear_height
        if frame.head_top_height is not None:
            return frame.head_top_height - self._features.head_top_above_ear
        return self._features.ear_height_default

    def in_bottom(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        cfg = self._cfg
        # 起始姿势时前臂常常略微朝向镜头，肘角时可信时不可信；底部只看「手腕在肩旁」，
        # 肘角可信时再要求它是弯着的。肘伸不伸直留到顶峰去卡（那里前臂竖直、肘角可信）
        elbow_bent = not arm.elbow_valid or arm.elbow_angle <= cfg.bottom_elbow_angle
        return (elbow_bent
                and arm.wrist_height <= cfg.bottom_height
                and abs(arm.wrist_outward) <= cfg.max_wrist_offset)

    def left_bottom(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        return arm.wrist_height >= self._cfg.start_height

    def is_rising(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        cfg = self._cfg
        elbow_not_bending = not arm.elbow_valid or arm.elbow_velocity >= -cfg.max_elbow_bend_rate
        return arm.wrist_height_velocity >= cfg.rise_velocity and elbow_not_bending

    def in_top(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        cfg = self._cfg
        return (arm.elbow_valid
                and arm.wrist_height >= cfg.top_height
                and arm.wrist_height >= self._ear_reference(frame) + cfg.top_wrist_above_ear  # 推过头顶
                and arm.elbow_height >= cfg.top_min_elbow_height  # 肘至少到肩部高度
                and arm.elbow_angle >= cfg.elbow_extension  # 肘伸直
                and abs(arm.wrist_outward) <= cfg.max_wrist_offset)

    def left_top(self, arm: ArmFeatures, frame: FeatureFrame) -> bool:
        return arm.wrist_height < self._cfg.top_exit_height

    def measure(self, arm: ArmFeatures) -> float:
        return arm.wrist_height


class ShoulderPressRecognizer(ExerciseRecognizer):
    name = "shoulder_press"

    def make_rules(self, side: str) -> ExerciseRules:
        return ShoulderPressRules(self._config, side)
