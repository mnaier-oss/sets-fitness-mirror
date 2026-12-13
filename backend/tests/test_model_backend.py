"""模型后端的边界：推理线程数由配置决定，换模型或换设备时上层的算法模块不用动。"""
from __future__ import annotations

import importlib
import re
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from config import BACKEND_DIR, AppConfig

ALGORITHM_MODULES = ["pose_processor", "exercise_features", "bilateral_coordinator",
                     "exercises.base", "exercises.lateral_raise", "exercises.shoulder_press", "exercise_manager"]
HEAVY_LIBRARIES = {"torch", "ultralytics", "cv2"}


class TestInferenceThreads(unittest.TestCase):
    def test_load_applies_the_configured_thread_count(self):
        try:
            import torch
            import ultralytics  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("没装 torch / ultralytics，跳过")
        pose = replace(AppConfig().pose, inference_threads=3)
        if not Path(pose.model_path).is_file():
            raise unittest.SkipTest("模型文件不存在，跳过")
        from pose_processor import PoseEstimator

        original = torch.get_num_threads()
        try:
            with mock.patch("ultralytics.YOLO") as yolo:
                PoseEstimator(pose)
            self.assertEqual(torch.get_num_threads(), 3)
            yolo.assert_called_once_with(str(pose.model_path))
        finally:
            torch.set_num_threads(original)


class TestAlgorithmModulesStayModelFree(unittest.TestCase):
    """动作识别只依赖 numpy：模型可以整个换掉（GPU、ONNX、OpenVINO），这些模块一行都不用改。"""

    def test_model_libraries_are_never_imported_at_module_level(self):
        top_level = re.compile(r"^(import|from)\s+(torch|ultralytics|cv2)\b")
        for name in ALGORITHM_MODULES:
            source = Path(importlib.import_module(name).__file__).read_text(encoding="utf-8")
            for number, line in enumerate(source.splitlines(), 1):
                self.assertIsNone(top_level.match(line), f"{name} 第 {number} 行在顶层导入了模型库：{line}")

    def test_importing_them_does_not_pull_in_model_libraries(self):
        # 在全新的解释器里导入：torch / ultralytics / cv2 不应该出现在已导入的模块里
        code = ("import sys; import " + ", ".join(ALGORITHM_MODULES) + "; "
                f"assert not {HEAVY_LIBRARIES!r} & set(sys.modules), sorted({HEAVY_LIBRARIES!r} & set(sys.modules))")
        result = subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
