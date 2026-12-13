"""生成一份合成的关键点录制：演示录制格式、测试回放和画曲线，不需要摄像头。

    python tools/make_demo_recording.py [输出路径]      # 默认 recordings/demo_synthetic.jsonl

内容是两次「类似侧平举」的对称抬举（第二次幅度小一些、左右略有先后），两次之间有半秒没检测到人。
人体是按比例拼出来的，不是真人，只能验证工具和算法逻辑。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_config  # noqa: E402
from pose_processor import PoseProcessor  # noqa: E402
from recording import RecordingWriter, make_header  # noqa: E402
from tests.synthetic import Trajectory, frame_times, make_sequence  # noqa: E402

REST = 10.0


def rep(t0: float, peak: float, up: float, hold: float, down: float) -> list[tuple[float, float]]:
    return [(t0, REST), (t0 + up, peak), (t0 + up + hold, peak), (t0 + up + hold + down, REST)]


def main() -> int:
    backend_dir = Path(__file__).resolve().parents[1]
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else backend_dir / "recordings" / "demo_synthetic.jsonl"
    config = load_config(None)
    left = Trajectory([(0.0, REST)] + rep(1.0, 90.0, 1.2, 0.5, 1.2) + rep(4.8, 84.0, 1.0, 0.3, 1.4) + [(8.0, REST)])
    right = Trajectory([(0.0, REST)] + rep(1.05, 90.0, 1.2, 0.5, 1.2) + rep(5.0, 84.0, 1.0, 0.3, 1.4) + [(8.0, REST)])
    sequence = make_sequence(frame_times(8.0, 30.0), left, right, center=(320.0, 240.0), scale=120.0)

    processor = PoseProcessor(config.pose)
    writer = RecordingWriter(output, make_header(640, 480, config, {"tool": "make_demo_recording",
                                                                    "note": "synthetic body, not a real recording"}))
    for t, keypoints in sequence:
        lost = 3.9 <= t < 4.4  # 两次动作之间有半秒没检测到人
        pose = processor.process(None if lost else keypoints, t, 480.0)
        writer.write(pose, 0 if lost else 1, None if lost else 0.9)
    writer.close()
    print(f"wrote {writer.frames} frames -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
