"""把「一帧图像」到「运动特征」这段串起来：主体跟踪 → 人体局部坐标 → 运动特征。

摄像头调试工具和 WebSocket 服务共用这一段，保证调试时看到的数值和正式运行时算出来的完全一致。
有状态（平滑、速度、主体跟踪），只能在一个线程里用。
YOLO 推理本身不在这里：调用方可以先推理，再把检测结果交给 process()。
"""
from __future__ import annotations

from dataclasses import dataclass

from exercise_features import FeatureExtractor
from pose_processor import PersonDetection, PoseFrame, PoseProcessor, SubjectTracker


@dataclass
class PipelineFrame:
    timestamp: float  # 这一帧的真实时间戳（单调时钟，秒）
    subject: PersonDetection | None
    subject_id: int
    pose: PoseFrame
    features: "FeatureFrame"

    @property
    def pose_valid(self) -> bool:
        return self.pose.valid


class PosePipeline:
    def __init__(self, config) -> None:
        self._config = config
        self.tracker = SubjectTracker()
        self.pose_processor = PoseProcessor(config.pose)
        self.feature_extractor = FeatureExtractor(config)

    def reset(self) -> None:
        self.tracker.reset()
        self.pose_processor.reset()
        self.feature_extractor.reset()

    def track_pose(self, detections: list[PersonDetection], timestamp: float, image_height: float,
                   image_width: float | None = None) -> tuple[PersonDetection | None, int, PoseFrame]:
        """持续跟踪同一主体，暂停预览只需要到这一步。"""
        subject, subject_id = self.tracker.update(detections, timestamp)
        pose = self.pose_processor.process(
            subject.keypoints if subject is not None else None,
            timestamp,
            image_height,
            subject.bbox if subject is not None else None,
            image_width,
        )
        return subject, subject_id, pose

    def process(self, detections: list[PersonDetection], timestamp: float, image_height: float,
                image_width: float | None = None) -> PipelineFrame:
        subject, subject_id, pose = self.track_pose(detections, timestamp, image_height, image_width)
        features = self.feature_extractor.update(pose)
        return PipelineFrame(timestamp, subject, subject_id, pose, features)

    def process_keypoints(self, keypoints, timestamp: float, image_height: float, bbox=None, subject_id: int = 0,
                          image_width: float | None = None):
        """回放用：跳过检测和主体跟踪，直接喂关键点。"""
        pose = self.pose_processor.process(keypoints, timestamp, image_height, bbox, image_width)
        return PipelineFrame(timestamp, None, subject_id, pose, self.feature_extractor.update(pose))
