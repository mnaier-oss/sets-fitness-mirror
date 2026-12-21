"""第一层：YOLO 关键点 → 人体局部坐标。

只做四件事：置信度检查、建立人体局部坐标系、坐标归一化、关键点平滑，外加一个「这一帧的姿态能不能用」的判断。
这里不出现任何动作语义。

坐标约定（COCO）：5 左肩、6 右肩、11 左髋、12 右髋。「左」指人体解剖左，正对摄像头时落在画面右侧。
前端把画面镜像显示不影响这里：后端拿到的始终是未镜像的原始帧，左右的含义不会被镜像弄反。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

NOSE = 0
LEFT_EYE, RIGHT_EYE = 1, 2
LEFT_EAR, RIGHT_EAR = 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
NUM_KEYPOINTS = 17

KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


class PoseReason(str, Enum):
    """姿态不可用的原因。发给前端时原样带过去，方便提示用户怎么调整站姿。"""

    OK = "OK"
    NO_PERSON = "NO_PERSON"
    SHOULDER_NOT_VISIBLE = "SHOULDER_NOT_VISIBLE"
    HIP_NOT_VISIBLE = "HIP_NOT_VISIBLE"
    TRUNK_TOO_SHORT = "TRUNK_TOO_SHORT"  # 躯干太短：人离镜头太远，或髋部关键点不准
    SHOULDER_TOO_NARROW = "SHOULDER_TOO_NARROW"  # 肩宽小到不合常理：退化或错配的检测结果
    TURNED_TOO_FAR = "TURNED_TOO_FAR"  # 肩宽相对躯干长缩得太多：明显侧身或转身
    TRUNK_TILTED = "TRUNK_TILTED"  # 躯干轴偏离画面竖直方向太多：弯腰、躺着，或摄像头被转了 90°
    FRAME_SKEWED = "FRAME_SKEWED"  # 肩线和躯干轴明显不垂直：扭身，或左右关键点认错
    SHOULDERS_TILTED = "SHOULDERS_TILTED"  # 坐姿模式：肩线歪得太多（人或摄像头明显倾斜）
    TOO_FAR_OR_TURNED = "TOO_FAR_OR_TURNED"  # 坐姿模式：肩宽相对画面太小，离太远或侧得太厉害


@dataclass(frozen=True)
class BodyFrame:
    """人体局部坐标系（单位：像素）。原点是肩部中点，横轴指向人体右侧，纵轴指向人体下方。

    axis_source 说明纵轴是怎么来的：
    - "hips"：肩中点 → 髋中点（髋在画面里，最准），此时 trunk_length 是实测的躯干长
    - "shoulders"：垂直于肩线的方向（坐姿，髋不在画面里），trunk_length 为 NaN
    """

    shoulder_mid: np.ndarray
    hip_mid: np.ndarray | None
    ex: np.ndarray
    ey: np.ndarray
    shoulder_width: float
    trunk_length: float
    axis_source: str

    def normalize(self, points_xy: np.ndarray) -> np.ndarray:
        """像素坐标 → (u, v)。u 向人体右侧为正，v 向下为正，都除以肩宽。"""
        rel = points_xy - self.shoulder_mid
        return np.stack((rel @ self.ex, rel @ self.ey), axis=1) / self.shoulder_width

    def to_dict(self) -> dict[str, Any]:
        return {
            "shoulder_mid": [_num(v, 1) for v in self.shoulder_mid],
            "hip_mid": None if self.hip_mid is None else [_num(v, 1) for v in self.hip_mid],
            "ex": [_num(v, 3) for v in self.ex],
            "ey": [_num(v, 3) for v in self.ey],
            "shoulder_width": _num(self.shoulder_width, 1),
            "trunk_length": _num(self.trunk_length, 1),
            "axis_source": self.axis_source,
        }


def _num(value, digits: int) -> float | None:
    """NaN / inf 统一输出成 null：JSON 里出现 NaN 会让浏览器的 JSON.parse 直接报错。"""
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


@dataclass
class PoseFrame:
    """一帧的姿态结果。动作识别只认这个结构，不直接碰 YOLO 的输出。"""

    timestamp: float
    valid: bool
    reason: PoseReason
    local: np.ndarray  # (17, 2) 平滑后的 (u, v)，看不见的点是 NaN
    local_raw: np.ndarray  # (17, 2) 未平滑，调试用
    visible: np.ndarray  # (17,) 置信度达标的点
    confidence: np.ndarray  # (17,)
    keypoints_px: np.ndarray  # (17, 2) 原始像素坐标
    frame: BodyFrame | None
    bbox: tuple[float, float, float, float] | None

    def to_dict(self, keypoint_digits: int = 1) -> dict[str, Any]:
        """转成可以直接发送或落盘的字典，NaN 一律输出成 null。

        keypoint_digits 是像素坐标保留的小数位：走 WebSocket 画骨架时 1 位足够，写录制文件要多留几位才能精确重放。
        """
        return {
            "valid": self.valid,
            "reason": self.reason.value,
            "keypoints": [[_num(x, keypoint_digits), _num(y, keypoint_digits), _num(c, 3)]
                          for (x, y), c in zip(self.keypoints_px, self.confidence)],
            "bbox": [_num(v, 1) for v in self.bbox] if self.bbox is not None else None,
            "frame": self.frame.to_dict() if self.frame is not None else None,
        }


class PoseProcessor:
    """关键点 → 人体局部坐标。有状态：保留上一帧的平滑结果。只能在一个线程里用。"""

    def __init__(self, config) -> None:
        self._cfg = config
        # 把「参考帧间隔下的 alpha」换算成时间常数（秒）。alpha = dt / (tau + dt) 是一阶低通的精确离散化：
        # 对匀速运动的滞后恒等于 tau，和帧率高低、帧间隔是否均匀都没有关系
        self._tau = config.ema_reference_dt * (1.0 - config.ema_alpha) / config.ema_alpha
        self._smoothed: np.ndarray | None = None
        self._last_valid_ts: float | None = None

    def reset(self) -> None:
        self._smoothed = None
        self._last_valid_ts = None

    def process(
        self,
        keypoints: np.ndarray | None,
        timestamp: float,
        image_height: float,
        bbox: tuple[float, float, float, float] | None = None,
        image_width: float | None = None,
    ) -> PoseFrame:
        if keypoints is None:
            return self._invalid(timestamp, PoseReason.NO_PERSON, np.full((NUM_KEYPOINTS, 2), np.nan),
                                 np.zeros(NUM_KEYPOINTS), bbox)
        kps = np.asarray(keypoints, dtype=float).reshape(NUM_KEYPOINTS, 3)
        confidence = kps[:, 2]
        visible = np.nan_to_num(confidence, nan=0.0) >= self._cfg.keypoint_confidence
        xy = kps[:, :2]
        frame, reason = self._build_frame(xy, visible, image_height, image_width)
        if frame is None:
            return self._invalid(timestamp, reason, xy, confidence, bbox)

        local_raw = frame.normalize(xy)
        local_raw[~visible] = np.nan

        # 隔太久的旧状态不接着用：直接以当前帧重新起步，避免拿历史坐标去平滑。
        # 两帧时间戳相同（时间没有前进）时也一样，否则平滑系数为 0，姿态会一直冻在旧位置
        stale = (self._smoothed is None or self._last_valid_ts is None
                 or not 0.0 < timestamp - self._last_valid_ts <= self._cfg.ema_max_gap)
        if stale:
            local = local_raw
        else:
            dt = max(timestamp - self._last_valid_ts, 1e-6)
            alpha = dt / (self._tau + dt)
            blended = self._smoothed + alpha * (local_raw - self._smoothed)
            # 重新出现的点从当前值起步，不从 NaN 里「平滑」出来
            local = np.where(np.isnan(self._smoothed) | np.isnan(local_raw), local_raw, blended)
        self._smoothed = local
        self._last_valid_ts = timestamp

        return PoseFrame(timestamp, True, PoseReason.OK, local, local_raw, visible, confidence, xy, frame, bbox)

    def _invalid(self, timestamp, reason, xy, confidence, bbox) -> PoseFrame:
        nan_local = np.full((NUM_KEYPOINTS, 2), np.nan)
        return PoseFrame(timestamp, False, reason, nan_local, nan_local.copy(), np.zeros(NUM_KEYPOINTS, dtype=bool),
                         confidence, xy, None, bbox)

    def _build_frame(self, xy: np.ndarray, visible: np.ndarray, image_height: float, image_width: float | None = None):
        cfg = self._cfg
        if not (visible[LEFT_SHOULDER] and visible[RIGHT_SHOULDER]):
            return None, PoseReason.SHOULDER_NOT_VISIBLE
        shoulder_mid = (xy[LEFT_SHOULDER] + xy[RIGHT_SHOULDER]) / 2.0
        across = xy[RIGHT_SHOULDER] - xy[LEFT_SHOULDER]
        width = float(np.linalg.norm(across))
        if width < cfg.min_shoulder_width_px:
            return None, PoseReason.SHOULDER_TOO_NARROW

        hips_visible = bool(visible[LEFT_HIP] and visible[RIGHT_HIP])
        if not hips_visible and cfg.require_hips:
            return None, PoseReason.HIP_NOT_VISIBLE

        if hips_visible:
            hip_mid = (xy[LEFT_HIP] + xy[RIGHT_HIP]) / 2.0
            down = hip_mid - shoulder_mid
            trunk = float(np.linalg.norm(down))
            if trunk < cfg.min_trunk_length_ratio * image_height or trunk < 1e-6:
                return None, PoseReason.TRUNK_TOO_SHORT
            if width < cfg.min_shoulder_trunk_ratio * trunk:
                return None, PoseReason.TURNED_TOO_FAR
            ex = across / width
            ey = down / trunk
            # 图像坐标 y 向下，所以 ey[1] 就是躯干轴与「画面正下方」夹角的余弦
            if ey[1] < math.cos(math.radians(cfg.max_trunk_tilt_deg)):
                return None, PoseReason.TRUNK_TILTED
            # 肩线与躯干轴的夹角 = 90° - (ex 与 ey 的夹角)，偏离垂直的上限换算成 |ex·ey| 的上限
            if abs(float(ex @ ey)) > math.sin(math.radians(cfg.max_shoulder_trunk_angle_deg)):
                return None, PoseReason.FRAME_SKEWED
            return BodyFrame(shoulder_mid, hip_mid, ex, ey, width, trunk, "hips"), PoseReason.OK

        # 坐姿：髋不在画面里。假设上躯干正对镜头、垂直于两肩连线，纵轴取肩线的垂线（朝画面下方）。
        # 这样摄像头稍微歪一点、或者两肩不完全一样高，坐标系会跟着肩线转，坐标不受影响。
        # 肩宽按画面宽度算：太小的话要么离得太远，要么检测到的根本不是训练者（比如墙上的人物照片）。
        reference_width = float(image_width) if image_width else image_height * 4.0 / 3.0
        if width < cfg.min_shoulder_width_ratio * reference_width:
            return None, PoseReason.TOO_FAR_OR_TURNED
        ex = across / width
        ey = np.array([ex[1], -ex[0]])
        if ey[1] < 0.0:
            ey = -ey
        if ey[1] < math.cos(math.radians(cfg.max_shoulder_tilt_deg)):
            return None, PoseReason.SHOULDERS_TILTED
        return BodyFrame(shoulder_mid, None, ex, ey, width, math.nan, "shoulders"), PoseReason.OK


@dataclass
class PersonDetection:
    keypoints: np.ndarray  # (17, 3) 原图像素坐标 + 置信度
    confidence: float
    bbox: tuple[float, float, float, float]


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """两个框的交并比（IoU）：完全不重叠是 0，完全重合是 1。"""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0.0 or height <= 0.0:
        return 0.0
    inter = width * height
    return inter / (_box_area(a) + _box_area(b) - inter)


class SubjectTracker:
    """从一帧里的几个「人」里选出训练者，并且在帧与帧之间跟住同一个人。至多只有一个主体。

    画面里可能同时有训练者和背景里的人物照片、挂画。只按置信度选的话，哪一帧照片的分数更高，
    主体就会跳到照片上，状态机看到的是手臂瞬移，这一下动作就废了。所以：
    - 刚开始选人：取框最大的那个（离镜头最近的人），不看置信度
    - 之后每一帧：只认和上一帧的框还重叠、大小也差不多的那个，别的检测一概不碰
    - 跟丢了：先空着等一会儿（这一帧按「没看到人」处理），等满 hold_seconds 才重新选人
    人离开画面再回来，subject_id 加一，录制和调试时用它看出哪里断过。
    """

    MIN_OVERLAP = 0.3        # 和上一帧的框至少要有这么多交并比，才算同一个人
    MIN_AREA_RATIO = 0.5     # 一帧之内框的面积不会缩掉一半以上（照片通常比近处的人小得多）
    MAX_AREA_RATIO = 2.0     # 也不会突然大出一倍
    hold_seconds = 1.0       # 跟丢之后最多空等这么久

    def __init__(self) -> None:
        self.subject_id = 0
        self._present = False
        self._box: tuple[float, float, float, float] | None = None
        self._missing_since: float | None = None

    def reset(self) -> None:
        self._present = False
        self._box = None
        self._missing_since = None

    def update(self, detections: list[PersonDetection],
               timestamp: float | None = None) -> tuple[PersonDetection | None, int]:
        if self._present and self._box is not None:
            same = [d for d in detections if self._is_same_subject(d.bbox)]
            if same:
                self._missing_since = None
                return self._take(same)
            if timestamp is not None:  # 跟丢了：先空着等，不让背景里的照片趁虚而入
                if self._missing_since is None:
                    self._missing_since = timestamp
                if timestamp - self._missing_since < self.hold_seconds:
                    return None, self.subject_id
            self._present = False  # 没给时间戳，或者已经等满：重新选人
        self._missing_since = None
        if not detections:
            return None, self.subject_id
        self._present = True
        self.subject_id += 1
        return self._take(detections)

    def _is_same_subject(self, box: tuple[float, float, float, float]) -> bool:
        ratio = _box_area(box) / _box_area(self._box)
        return (_overlap(box, self._box) >= self.MIN_OVERLAP
                and self.MIN_AREA_RATIO <= ratio <= self.MAX_AREA_RATIO)

    def _take(self, candidates: list[PersonDetection]) -> tuple[PersonDetection, int]:
        subject = max(candidates, key=lambda d: _box_area(d.bbox))  # 框最大 = 离镜头最近
        self._box = subject.bbox
        return subject, self.subject_id


class PoseEstimator:
    """YOLO11n-Pose 的薄封装：load() 加载一次，之后每次推理复用，release() 释放。

    接口固定为 load / warmup / infer / release。本阶段只有 CPU 实现；以后要上 GPU，写一个接口相同的实现替换即可，
    上层的动作算法不用动。ultralytics / torch 只在这个类里导入，其余算法模块只依赖 numpy，可以脱离模型单独测试。
    """

    WARMUP_SIZE = (480, 640)  # 预热用的画面尺寸（高, 宽），和正式推理时浏览器发来的帧一致

    def __init__(self, config, load: bool = True) -> None:
        self._cfg = config
        self._model = None
        self._device: str | None = None
        if load:
            self.load()

    def load(self) -> None:
        """加载模型权重。只会加载一次，重复调用没有副作用。"""
        if self._model is not None:
            return
        import torch  # 延迟导入：不装 torch 也能测试坐标和状态机
        from ultralytics import YOLO

        path = Path(self._cfg.model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到姿态模型 {path}。请把 yolo11n-pose.pt 放到 backend/models/ 下。")
        self._device = self._cfg.device or ("0" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(self._cfg.inference_threads)  # 线程太多只会抢处理器，并不会更快
        self._model = YOLO(str(path))

    def release(self) -> None:
        self._model = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return str(self._device)

    def warmup(self, rounds: int = 3, size: tuple[int, int] = WARMUP_SIZE) -> float:
        """进程里第一次推理要花几秒钟做初始化，启动时先跑掉它。

        走的是和正式推理完全相同的 infer()，用的画面尺寸也一样。返回预热耗时（秒）。
        """
        import time

        start = time.perf_counter()
        height, width = size
        image = np.full((height, width, 3), 114, dtype=np.uint8)
        for _ in range(rounds):
            self.infer(image)
        return time.perf_counter() - start

    def infer(self, image_bgr: np.ndarray) -> list[PersonDetection]:
        if self._model is None:
            raise RuntimeError("模型还没有加载，先调用 load()")
        result = self._model(
            image_bgr,
            imgsz=self._cfg.img_size,
            conf=self._cfg.box_confidence,
            iou=self._cfg.nms_iou,
            max_det=self._cfg.max_detections,
            device=self._device,
            **({"quantize": 16} if self._cfg.half and self._device != "cpu" else {}),
            verbose=False,
        )[0]
        if result.keypoints is None or result.keypoints.xy is None or len(result.boxes) == 0:
            return []
        xy = result.keypoints.xy.cpu().numpy()
        conf = result.keypoints.conf
        keypoint_conf = conf.cpu().numpy() if conf is not None else np.ones((len(xy), NUM_KEYPOINTS))
        boxes = result.boxes.xyxy.cpu().numpy()
        box_conf = result.boxes.conf.cpu().numpy()
        detections = []
        for i in range(len(xy)):
            keypoints = np.concatenate((xy[i], keypoint_conf[i][:, None]), axis=1).astype(float)
            detections.append(PersonDetection(keypoints, float(box_conf[i]), tuple(float(v) for v in boxes[i])))
        return detections
