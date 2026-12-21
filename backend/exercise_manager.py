"""动作识别的入口：根据前端选的动作，调用对应的识别器。

计数以这里为准：每次有效动作产生一个 RepEvent（带全局唯一的 event_id）。
暂停时不给识别器喂新帧，状态原地冻结；恢复时放弃正在进行的周期，要求回到起始姿势重新开始。
"""
from __future__ import annotations

from typing import Any

from exercise_features import FeatureFrame
from exercises.base import RepEvent

# 动作名 → 识别器。名字就是前端协议里的 exercise 字段
RECOGNIZERS = {
    "lateral_raise": ("exercises.lateral_raise", "LateralRaiseRecognizer"),
    "shoulder_press": ("exercises.shoulder_press", "ShoulderPressRecognizer"),
}
MODES = ("bilateral",)


class ExerciseManager:
    def __init__(self, config) -> None:
        self._config = config
        self.status = "idle"  # idle | running | paused
        self.exercise: str | None = None
        self._recognizer = None

    def start_exercise(self, name: str, mode: str = "bilateral") -> dict[str, Any]:
        if name not in RECOGNIZERS:
            raise ValueError(f"未知的动作 {name!r}，可用：{', '.join(RECOGNIZERS)}")
        if mode not in MODES:
            raise ValueError(f"未知的训练模式 {mode!r}，可用：{', '.join(MODES)}（单侧模式第一期不做）")
        import importlib

        module_name, class_name = RECOGNIZERS[name]
        recognizer_class = getattr(importlib.import_module(module_name), class_name)
        self._recognizer = recognizer_class(self._config)
        self.exercise = name
        self.status = "running"
        return self.state()

    def pause(self) -> None:
        if self.status == "running":
            self.status = "paused"

    def start_template(self, template) -> dict[str, Any]:
        """Use one numeric template with the same lifecycle and RepEvent as built-in rules."""
        from exercises.learned import LearnedRecognizer
        self._recognizer = LearnedRecognizer(self._config, template)
        self.exercise = self._recognizer.name
        self.status = "running"
        return self.state()

    def resume(self) -> None:
        if self.status == "paused":
            self._recognizer.restart_cycles("RESUMED")
            self.status = "running"

    def abort_cycles(self, reason: str) -> None:
        """一帧处理出错后调用：放弃做到一半的动作，已经确认的次数保留。"""
        if self.status == "running" and self._recognizer is not None:
            self._recognizer.restart_cycles(reason)

    def stop(self) -> dict[str, Any]:
        final = self.state()
        self._recognizer = None
        self.exercise = None
        self.status = "idle"
        return final

    def process(self, features: FeatureFrame) -> list[RepEvent]:
        """喂一帧特征。只在运行状态才推进状态机。"""
        if self.status != "running" or self._recognizer is None:
            return []
        return self._recognizer.update(features)

    def state(self) -> dict[str, Any]:
        if self._recognizer is None:
            return {"exercise": None, "status": self.status, "rep_count": 0}
        return {"exercise": self.exercise, "status": self.status, **self._recognizer.output().to_dict()}
