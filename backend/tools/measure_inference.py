"""测量推理性能：模型加载、首次推理、预热、稳态耗时，以及不同输入尺寸的影响。

    python tools/measure_inference.py                              # 空白图计时
    python tools/measure_inference.py --json measurements/inference_cpu.json
    python tools/measure_inference.py --sample-video 某段摄像头录像      # 再用真人画面比较不同尺寸下的关键点偏差

首次推理要花两秒多做一些一次性的初始化，所以服务必须在启动时预热完才报告就绪。
稳态耗时按「轮次交错」测：每一轮把所有尺寸各跑一次，系统负载随时间的起伏会均摊到每个尺寸上，
不会被算到某一个尺寸头上。
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import config_to_dict, load_config  # noqa: E402
from pose_processor import KEYPOINT_NAMES, PoseEstimator  # noqa: E402

SIZES = [(640, 640), (640, 480), (640, 360), (1280, 720), (1920, 1080)]  # (宽, 高)，都会被缩放到 img_size 再推理


def _timed_imports() -> dict[str, int]:
    start = time.perf_counter()
    import torch  # noqa: F401

    torch_ms = 1000.0 * (time.perf_counter() - start)
    start = time.perf_counter()
    import ultralytics  # noqa: F401

    return {"torch_ms": round(torch_ms), "ultralytics_ms": round(1000.0 * (time.perf_counter() - start))}


def _stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "median_ms": round(statistics.median(ordered), 2),
        "min_ms": round(ordered[0], 2),
        "p95_ms": round(ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)], 2),
        "fps": round(1000.0 / statistics.median(ordered), 1),
    }


def _infer_ms(estimator: PoseEstimator, image: np.ndarray) -> float:
    start = time.perf_counter()
    estimator.infer(image)
    return 1000.0 * (time.perf_counter() - start)


def _jpeg_cost(width: int, height: int) -> dict[str, float]:
    image = np.zeros((height, width, 3), np.uint8)
    _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    encode, decode = [], []
    for _ in range(20):
        start = time.perf_counter()
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        encode.append(1000.0 * (time.perf_counter() - start))
        start = time.perf_counter()
        cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        decode.append(1000.0 * (time.perf_counter() - start))
    return {"jpeg_kib": round(len(buffer) / 1024, 1), "encode_median_ms": round(statistics.median(encode), 2),
            "decode_median_ms": round(statistics.median(decode), 2)}


def _environment() -> dict[str, str]:
    import torch
    import ultralytics

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "torch_threads_during_inference": str(torch.get_num_threads()),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def measure_blank(estimator: PoseEstimator, rounds: int, repeat: int = 20) -> dict[str, object]:
    square = np.full((640, 640, 3), 114, dtype=np.uint8)
    first_inference_ms = _infer_ms(estimator, square)

    start = time.perf_counter()
    estimator.warmup(rounds)
    warmup_ms = 1000.0 * (time.perf_counter() - start)

    images = {f"{width}x{height}": np.full((height, width, 3), 114, dtype=np.uint8) for width, height in SIZES}
    first_call = {name: _infer_ms(estimator, image) for name, image in images.items()}

    samples: dict[str, list[float]] = {name: [] for name in images}
    round_medians: list[float] = []
    for _ in range(repeat):
        values = []
        for name, image in images.items():
            ms = _infer_ms(estimator, image)
            samples[name].append(ms)
            values.append(ms)
        round_medians.append(statistics.median(values))

    by_size = {}
    for (width, height), name in zip(SIZES, images):
        by_size[name] = {"first_call_ms": round(first_call[name], 1), "steady": _stats(samples[name]),
                         **_jpeg_cost(width, height)}
    return {
        "first_inference_ms": round(first_inference_ms),
        "warmup_rounds": rounds,
        "warmup_ms": round(warmup_ms),
        "rounds": repeat,
        "round_median_ms": {"min": round(min(round_medians), 1), "max": round(max(round_medians), 1)},
        "by_input_size": by_size,
    }


def _sample_frames(video_path: str, count: int) -> list[np.ndarray]:
    """从视频里均匀抽 count 帧。这类 AVI 常常不写总帧数，所以整段扫一遍、先每 15 帧留一张，最后再均匀挑。"""
    capture = cv2.VideoCapture(video_path)
    kept: list[np.ndarray] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % 15 == 0:
            kept.append(frame)
        index += 1
    capture.release()
    if not kept:
        return []
    picks = np.linspace(0, len(kept) - 1, num=min(count, len(kept))).astype(int)
    return [kept[i] for i in sorted(set(picks.tolist()))]


def _pad_to(frame: np.ndarray, width: int, height: int):
    """按比例缩放后居中贴到 width×height 的灰底画布上，不裁掉任何内容。返回 (图像, 反向映射参数)。"""
    fh, fw = frame.shape[:2]
    scale = min(width / fw, height / fh)
    new_w, new_h = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interpolation)
    canvas = np.full((height, width, 3), 114, np.uint8)
    off_x, off_y = (width - new_w) // 2, (height - new_h) // 2
    canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized
    return canvas, off_x, off_y, new_w / fw, new_h / fh


def _deviation(baseline: list, other: list) -> dict[str, object] | None:
    """逐帧比较关键点（只比两边置信度都 ≥ 0.5 的点），按点分别统计偏差。

    只报「每帧最差的那个点」会被一个贴着画面边缘、置信度刚过线的点带偏，所以这里给出全体点的均值、
    p95、最大值，并列出最不稳的三个点。
    """
    per_point: list[list[float]] = [[] for _ in range(17)]
    frames_compared = 0
    for base, candidate in zip(baseline, other):
        if base is None or candidate is None:
            continue
        usable = (base[:, 2] >= 0.5) & (candidate[:, 2] >= 0.5)
        if not usable.any():
            continue
        frames_compared += 1
        distances = np.linalg.norm(base[:, :2] - candidate[:, :2], axis=1)
        for index in np.where(usable)[0]:
            per_point[index].append(float(distances[index]))
    deltas = [d for values in per_point for d in values]
    if not deltas:
        return None
    ranked = sorted(((statistics.mean(values), KEYPOINT_NAMES[index]) for index, values in enumerate(per_point) if values),
                    reverse=True)
    return {
        "mean_px": round(statistics.mean(deltas), 2),
        "p95_px": round(float(np.percentile(deltas, 95)), 2),
        "max_px": round(max(deltas), 2),
        "points_compared": len(deltas),
        "frames_compared": frames_compared,
        "least_stable": [f"{name} {mean:.1f}px" for mean, name in ranked[:3]],
    }


def _area(box) -> float:
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def _iou(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _pick(detections, baseline_box, offset, scale):
    """挑出和基线框重叠最多的那个检测，保证各个尺寸比较的是同一个人（背景里可能还有人物照片）。

    baseline_box 是原始画面坐标，offset / scale 把它映射到当前尺寸的坐标系。
    """
    if not detections:
        return None
    if baseline_box is None:
        return max(detections, key=lambda det: _area(det.bbox))
    mapped = (offset[0] + baseline_box[0] * scale[0], offset[1] + baseline_box[1] * scale[1],
              offset[0] + baseline_box[2] * scale[0], offset[1] + baseline_box[3] * scale[1])
    best = max(detections, key=lambda det: _iou(det.bbox, mapped))
    return best if _iou(best.bbox, mapped) >= 0.3 else None


def measure_sample(estimator: PoseEstimator, video_path: str, count: int) -> dict[str, object]:
    """用真人画面的同一批帧，比较不同输入尺寸下的耗时和关键点偏差。

    偏差 = 把各尺寸下得到的关键点映射回原始画面坐标后，和原始尺寸结果的距离（像素）。
    各尺寸都和原始尺寸的同一个检测框对齐，只比较两边置信度都 ≥ 0.5 的关键点。
    """
    frames = _sample_frames(video_path, count)
    if not frames:
        return {"error": "no frames decoded"}
    base_w, base_h = frames[0].shape[1], frames[0].shape[0]
    sizes = [(base_w, base_h)] + [size for size in SIZES if size != (base_w, base_h)]
    baseline_boxes: list = []
    keypoints_by_size: dict[str, list] = {}
    result: dict[str, object] = {"frames": len(frames), "source_size": f"{base_w}x{base_h}", "sizes": {}}
    for width, height in sizes:
        times, person_frames, keypoints_list = [], 0, []
        for index, frame in enumerate(frames):
            if (width, height) == (base_w, base_h):
                image, offset, scale = frame, (0.0, 0.0), (1.0, 1.0)
            else:
                image, off_x, off_y, sx, sy = _pad_to(frame, width, height)
                offset, scale = (float(off_x), float(off_y)), (sx, sy)
            start = time.perf_counter()
            detections = estimator.infer(image)
            times.append(1000.0 * (time.perf_counter() - start))
            baseline_box = None if (width, height) == (base_w, base_h) else baseline_boxes[index]
            chosen = _pick(detections, baseline_box, offset, scale)
            keypoints = None
            if chosen is not None:
                person_frames += 1
                keypoints = chosen.keypoints.copy()
                keypoints[:, 0] = (keypoints[:, 0] - offset[0]) / scale[0]  # 映射回原始画面坐标
                keypoints[:, 1] = (keypoints[:, 1] - offset[1]) / scale[1]
                if (width, height) == (base_w, base_h):
                    baseline_boxes.append(chosen.bbox)
            elif (width, height) == (base_w, base_h):
                baseline_boxes.append(None)
            keypoints_list.append(keypoints)
        name = f"{width}x{height}"
        keypoints_by_size[name] = keypoints_list
        entry: dict[str, object] = {"infer": _stats(times), "frames_with_person": person_frames}
        if name != result["source_size"]:
            entry["keypoint_deviation_px"] = _deviation(keypoints_by_size[result["source_size"]], keypoints_list)
        result["sizes"][name] = entry
    return result


def _print_report(report: dict[str, object]) -> None:
    env = report["environment"]
    print(f"python {env['python']} | torch {env['torch']} | cuda {env['cuda_available']}"
          + (f" | gpu {env['gpu']}" if "gpu" in env else " | cpu only")
          + f" | torch threads during inference {env['torch_threads_during_inference']}")
    print(f"import torch        {report['imports']['torch_ms']:8d} ms   (只在进程启动时发生一次)")
    print(f"import ultralytics  {report['imports']['ultralytics_ms']:8d} ms")
    print(f"model load          {report['model_load_ms']:8.0f} ms   device {report['device']}")
    print(f"first inference     {report['blank']['first_inference_ms']:8d} ms   (一次性的初始化)")
    print(f"warmup x{report['blank']['warmup_rounds']}            {report['blank']['warmup_ms']:8d} ms")
    drift = report["blank"]["round_median_ms"]
    print(f"steady-state drift between rounds: round median {drift['min']}-{drift['max']} ms "
          f"(difference = system load fluctuation, not a per-size effect)")
    print()
    print(f"{'input size':12s} {'first call':>10s} {'median':>8s} {'p95':>8s} {'fps':>6s} {'jpeg KiB':>8s} {'decode':>7s}")
    for size, data in report["blank"]["by_input_size"].items():
        steady = data["steady"]
        print(f"{size:12s} {data['first_call_ms']:8.1f} ms {steady['median_ms']:6.1f} ms {steady['p95_ms']:6.1f} ms "
              f"{steady['fps']:6.1f} {data['jpeg_kib']:8.1f} {data['decode_median_ms']:5.2f} ms")
    sample = report.get("sample")
    if not sample:
        return
    if "error" in sample:
        print(f"\nsample video: {sample['error']}")
        return
    base = sample["sizes"][sample["source_size"]]
    print(f"\nsample video: {sample['frames']} frames of {sample['source_size']}, person detected in "
          f"{base['frames_with_person']} of them")
    for size, data in sample["sizes"].items():
        deviation = data.get("keypoint_deviation_px")
        text = ("n/a" if not deviation else
                f"mean {deviation['mean_px']:.1f}px  p95 {deviation['p95_px']:.1f}px  max {deviation['max_px']:.1f}px "
                f"({deviation['points_compared']} points) | least stable: {', '.join(deviation['least_stable'])}")
        print(f"  {size:12s} median {data['infer']['median_ms']:6.1f} ms | keypoint deviation vs source: {text}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", help="把完整结果写到这个 JSON 文件")
    parser.add_argument("--sample-video", help="真人画面的视频（比如之前的摄像头录像），用来比较不同尺寸的关键点偏差")
    parser.add_argument("--sample-frames", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3, help="预热轮数，和服务启动时保持一致")
    args = parser.parse_args()

    imports = _timed_imports()
    config = load_config()
    start = time.perf_counter()
    estimator = PoseEstimator(config.pose)
    model_load_ms = 1000.0 * (time.perf_counter() - start)
    print("measuring...", flush=True)

    report: dict[str, object] = {
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": None,  # 推理之后再读线程数：ultralytics 会在第一次推理时把它改成自己的默认值
        "imports": imports,
        "model_load_ms": round(model_load_ms),
        "device": estimator.device,
        "pose_config": {k: v for k, v in config_to_dict(config)["pose"].items() if k != "model_path"},
        "blank": measure_blank(estimator, args.rounds),
    }
    report["environment"] = _environment()
    if args.sample_video:
        report["sample"] = measure_sample(estimator, args.sample_video, args.sample_frames)
    _print_report(report)
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nsaved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
