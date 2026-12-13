"""合成人体关键点。用来验证几何、特征和状态机逻辑，代替不了真实摄像头测试。

坐标约定和真实画面一致：图像 x 向右、y 向下；人体正对镜头，所以解剖左手落在画面右侧（COCO 约定）。
身体比例（单位：肩宽）按成年人的粗略人体测量数据估计：上臂 1.0、前臂 0.77、躯干 1.45，不精确，
只保证几何关系自洽。
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

NUM_KEYPOINTS = 17
UPPER_ARM = 1.0
FOREARM = 0.77

# 解剖坐标：x 向人体右侧为正，y 向下。索引同 COCO
BODY = {
    0: (0.0, -0.48),   # nose
    1: (-0.14, -0.62),  # left_eye
    2: (0.14, -0.62),   # right_eye
    3: (-0.38, -0.53),  # left_ear
    4: (0.38, -0.53),   # right_ear
    5: (-0.5, 0.0),     # left_shoulder
    6: (0.5, 0.0),      # right_shoulder
    11: (-0.3, 1.45),   # left_hip
    12: (0.3, 1.45),    # right_hip
    13: (-0.3, 2.60),   # left_knee
    14: (0.3, 2.60),    # right_knee
    15: (-0.31, 3.75),  # left_ankle
    16: (0.31, 3.75),   # right_ankle
}
LEFT = {5, 7, 9, 11, 13, 15}
OUTWARD = {index: (-1.0 if index in LEFT else 1.0) for index in range(NUM_KEYPOINTS)}


def _direction(raise_deg: float, outward: float) -> np.ndarray:
    """抬举角 → 单位方向。0° 垂直向下，90° 向身体侧面水平，180° 垂直向上。"""
    rad = math.radians(raise_deg)
    return np.array([outward * math.sin(rad), math.cos(rad)])


def make_keypoints(
    center: Sequence[float] = (320.0, 240.0),
    scale: float = 60.0,
    left_arm: tuple[float, float] = (10.0, 170.0),
    right_arm: tuple[float, float] = (10.0, 170.0),
    curl: float = 1.0,
    yaw_deg: float = 0.0,
    tilt_deg: float = 0.0,
    confidence: float = 0.95,
    hidden: Iterable[int] = (),
) -> np.ndarray:
    """生成一帧 (17, 3) 的关键点：x, y, 置信度。

    left_arm / right_arm = (抬举角, 肘角)。curl = +1 表示前臂往头顶方向弯，-1 表示往身体方向弯。
    yaw_deg 是身体绕竖直轴转过的角度（正交投影下横向距离按 cos 缩短）；tilt_deg 是整个人绕肩中点倾斜。
    hidden 里的关键点置信度会压到 0.05，坐标放到画面外。
    """
    points = {index: np.array(point, dtype=float) for index, point in BODY.items()}
    for shoulder, elbow, wrist, (raise_deg, elbow_angle) in ((5, 7, 9, left_arm), (6, 8, 10, right_arm)):
        outward = OUTWARD[shoulder]
        elbow_point = points[shoulder] + UPPER_ARM * _direction(raise_deg, outward)
        fore = _direction(raise_deg + curl * (180.0 - elbow_angle), outward)
        points[elbow] = elbow_point
        points[wrist] = elbow_point + FOREARM * fore

    hidden = set(hidden)
    yaw = math.cos(math.radians(yaw_deg))
    tilt = math.radians(tilt_deg)
    rotation = np.array([[math.cos(tilt), -math.sin(tilt)], [math.sin(tilt), math.cos(tilt)]])
    kps = np.zeros((NUM_KEYPOINTS, 3))
    for index in range(NUM_KEYPOINTS):
        point = points.get(index)
        if point is None:
            point = points[0]  # 没单独定义的点（另一侧的眼耳等）借用相邻点，这里用不到它们
        rotated = rotation @ np.array([point[0] * yaw, point[1]])
        # 画面相对人体是镜像的：解剖右在画面左侧
        kps[index, 0] = center[0] - scale * rotated[0]
        kps[index, 1] = center[1] + scale * rotated[1]
        if index in hidden:
            kps[index, 0] = -1000.0
            kps[index, 1] = -1000.0
            kps[index, 2] = 0.05
        else:
            kps[index, 2] = confidence
    return kps


class Trajectory:
    """分段余弦过渡的轨迹：在 (时间, 数值) 关键点之间平滑变化，两端保持不变。"""

    def __init__(self, knots: Sequence[tuple[float, float]]) -> None:
        self._knots = sorted(knots)

    def __call__(self, t: float) -> float:
        knots = self._knots
        if t <= knots[0][0]:
            return knots[0][1]
        for (t0, v0), (t1, v1) in zip(knots, knots[1:]):
            if t <= t1:
                if t1 <= t0:
                    return v1
                ratio = 0.5 - 0.5 * math.cos(math.pi * (t - t0) / (t1 - t0))
                return v0 + (v1 - v0) * ratio
        return knots[-1][1]


def frame_times(duration: float, fps: float = 30.0, start: float = 0.0) -> list[float]:
    """按固定帧率取时间戳。真实情况帧率会波动，需要那种时间戳时用 irregular_times。"""
    count = int(round(duration * fps))
    return [start + i / fps for i in range(count)]


def irregular_times(duration: float, mean_fps: float = 30.0, jitter: float = 0.5, drop: float = 0.15,
                    seed: int = 0) -> list[float]:
    """模拟真实的到帧间隔：均值 1/mean_fps，上下随机抖动 jitter，再随机丢掉 drop 比例的帧。"""
    rng = np.random.default_rng(seed)
    times: list[float] = []
    t = 0.0
    mean = 1.0 / mean_fps
    while t < duration:
        if rng.random() >= drop:
            times.append(t)
        t += mean * (1.0 + rng.uniform(-jitter, jitter))
    return times


def make_sequence(
    times: Iterable[float],
    left: tuple[Trajectory, Trajectory] | Trajectory,
    right: tuple[Trajectory, Trajectory] | Trajectory | None = None,
    **body_kwargs,
) -> list[tuple[float, np.ndarray]]:
    """按时间戳生成关键点序列。left / right 是 (抬举角, 肘角) 两条轨迹，或只给抬举角（肘角固定 170°）。

    轨迹是任何「时间 → 数值」的可调用对象，比如 Trajectory 或 lambda t: 20 + 60 * t。
    """
    def pair(spec):
        if callable(spec):
            return spec, (lambda t: 170.0)
        return spec

    left_raise, left_elbow = pair(left)
    right_raise, right_elbow = pair(right if right is not None else left)
    sequence = []
    for t in times:
        kps = make_keypoints(left_arm=(left_raise(t), left_elbow(t)), right_arm=(right_raise(t), right_elbow(t)),
                             **body_kwargs)
        sequence.append((t, kps))
    return sequence
