"""把录制的关键点时间序列重新喂给算法，打印统计并画出曲线。

    python tools/replay.py recordings/stand.jsonl                  # 概要：帧时序、有效率、特征范围
    python tools/replay.py recordings/stand.jsonl --plot           # 另存角度 / 速度 / 位置曲线（同目录同名 .png）
    python tools/replay.py recordings/stand.jsonl --trace          # 再逐帧打印
    python tools/replay.py recordings/stand.jsonl --params my.json # 换一套参数重跑

重放用的是录制时的真实时间戳，丢帧和帧间隔抖动都会原样重现。
「真实摄像头特征验证」里程碑靠它收尾：先录一段，再对着曲线和当前阈值比较，决定阈值怎么调。
（动作识别器做好之后，这里会同时重跑状态机并报告计数和状态转换。）
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import config_to_dict, load_config  # noqa: E402
from exercise_manager import RECOGNIZERS  # noqa: E402
from pipeline import PosePipeline  # noqa: E402
from recording import read_recording, record_to_keypoints  # noqa: E402

METRICS = (("raise angle", "deg", "raise_angle", 1), ("elbow angle", "deg", "elbow_angle", 1),
           ("wrist height", "sw", "wrist_height", 2), ("wrist outward", "sw", "wrist_outward", 2),
           ("raise velocity", "deg/s", "raise_velocity", 1), ("wrist velocity", "sw/s", "wrist_height_velocity", 2))


def replay_records(header: dict, records: list[dict], config) -> list:
    """按录制时的真实时间戳，把关键点重新喂给同一条算法链路。"""
    pipeline = PosePipeline(config)
    width = float(header.get("image", {}).get("width", 0)) or None
    height = float(header.get("image", {}).get("height", 480))
    frames = []
    for record in records:
        bbox = tuple(float(v) for v in record["bbox"]) if record.get("bbox") else None
        frames.append(pipeline.process_keypoints(record_to_keypoints(record), float(record["t"]), height, bbox,
                                                  int(record.get("subject_id", 0)), width))
    return frames


def _range(values) -> dict[str, float] | None:
    vals = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if vals.size == 0:
        return None
    p5, p50, p95 = np.percentile(vals, [5, 50, 95])
    return {"min": float(vals.min()), "p5": float(p5), "median": float(p50), "p95": float(p95), "max": float(vals.max())}


def _fmt_range(r: dict[str, float], digits: int) -> str:
    return (f"min {r['min']:8.{digits}f}   p5 {r['p5']:8.{digits}f}   median {r['median']:8.{digits}f}   "
            f"p95 {r['p95']:8.{digits}f}   max {r['max']:8.{digits}f}")


def quiet_window(frames, side: str, window: float = 1.0) -> dict | None:
    """找最安稳的 1 秒：这一秒里抬举角的标准差最小。用它读静息姿势和关键点的噪声水平。"""
    rows = [(f.timestamp, getattr(f.features, side)) for f in frames if getattr(f.features, side).valid]
    best = None
    start = 0
    for end in range(len(rows)):
        while rows[end][0] - rows[start][0] > window:
            start += 1
        if rows[end][0] - rows[start][0] < window * 0.9:
            continue
        segment = rows[start:end + 1]
        values = [arm.raise_angle for _, arm in segment]
        spread = float(np.std(values))
        if len(values) >= 8 and (best is None or spread < best[0]):
            best = (spread, segment)
    if best is None:
        return None

    def stat(name: str) -> tuple[float, float]:
        vals = [getattr(arm, name) for _, arm in best[1] if math.isfinite(getattr(arm, name))]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (math.nan, math.nan)

    segment = best[1]
    return {"t0": segment[0][0], "t1": segment[-1][0], "n": len(segment), "raise": stat("raise_angle"),
            "elbow": stat("elbow_angle"), "height": stat("wrist_height"), "outward": stat("wrist_outward")}


def _param_differences(header: dict, config) -> list[str]:
    recorded = header.get("pose_config") or {}
    current = config_to_dict(config)["pose"]
    return [f"{key}={value} (now {current[key]})" for key, value in recorded.items()
            if key in current and key != "model_path" and current[key] != value]


def summary_lines(header: dict, records: list[dict], frames: list, config, path) -> list[str]:
    image = header.get("image", {})
    pose_cfg = header.get("pose_config") or {}
    lines = [
        f"recording : {path}",
        f"recorded  : {header.get('created_at', '?')} | image {image.get('width')}x{image.get('height')} | "
        f"model {Path(str(pose_cfg.get('model_path', '?'))).name} | imgsz {pose_cfg.get('img_size')} | "
        f"tool {header.get('tool', '?')}",
    ]
    differences = _param_differences(header, config)
    if differences:
        lines.append("note      : replay uses the CURRENT pose params; the recording was made with " + ", ".join(differences))
    if len(records) < 2:
        lines.append("too few frames to summarize")
        return lines

    stamps = np.array([float(r["t"]) for r in records])
    gaps = np.diff(stamps) * 1000.0
    duration = float(stamps[-1] - stamps[0])
    stalls = int((gaps > 2.5 * np.median(gaps)).sum())
    lines.append(f"timing    : {len(stamps)} frames over {duration:.2f} s | mean {(len(stamps) - 1) / duration:.1f} fps | "
                 f"frame gap ms median {np.median(gaps):.1f}, max {gaps.max():.1f} | gaps > 2.5x median: {stalls}")
    reasons = Counter(f.pose.reason.value for f in frames)
    valid = sum(f.pose_valid for f in frames)
    lines.append(f"pose      : valid {valid}/{len(frames)} ({100 * valid / len(frames):.1f}%) | "
                 + (" , ".join(f"{k} {v}" for k, v in reasons.most_common() if k != "OK") or "no invalid frames"))
    lines.append(f"subjects  : {list(dict.fromkeys(f.subject_id for f in frames))}")
    diffs = []
    for record, frame in zip(records, frames):
        recorded_width = (record.get("frame") or {}).get("shoulder_width")
        if frame.pose.frame is not None and recorded_width is not None:
            diffs.append(abs(frame.pose.frame.shoulder_width - recorded_width))
    if diffs:
        lines.append(f"replay    : body frame recomputed from keypoints matches the recording "
                     f"(max |delta shoulder width| {max(diffs):.3f} px over {len(diffs)} frames)")

    for side in ("left", "right"):
        arms = [getattr(f.features, side) for f in frames]
        ok = [arm for arm in arms if arm.valid]
        lines += ["", f"{side.upper():5s} valid {len(ok)}/{len(frames)} ({100 * len(ok) / max(len(frames), 1):.1f}%)"]
        for label, unit, metric, digits in METRICS:
            r = _range(getattr(arm, metric) for arm in ok)
            lines.append(f"   {label:15s} [{unit:5s}] {_fmt_range(r, digits) if r else 'n/a'}")
        quiet = quiet_window(frames, side)
        if quiet:
            lines.append(f"   quietest 1 s (t = {quiet['t0']:.2f}-{quiet['t1']:.2f}, {quiet['n']} frames): "
                         f"raise {quiet['raise'][0]:.1f} +- {quiet['raise'][1]:.1f} deg | "
                         f"elbow {quiet['elbow'][0]:.1f} +- {quiet['elbow'][1]:.1f} deg | "
                         f"wrist height {quiet['height'][0]:.2f} +- {quiet['height'][1]:.2f} | "
                         f"wrist outward {quiet['outward'][0]:.2f} +- {quiet['outward'][1]:.2f}")

    lr, sp = config.lateral_raise, config.shoulder_press
    lines += [
        "",
        "thresholds in use (initial values, not calibrated yet):",
        f"   lateral_raise   raise angle: return {lr.return_angle:g} / start {lr.start_angle:g} / top {lr.top_angle:g} / "
        f"top exit {lr.top_exit_angle:g} deg | wrist height {lr.top_wrist_height_min:g}..{lr.top_wrist_height_max:g} | "
        f"wrist outward >= {lr.top_min_wrist_outward:g}",
        f"   shoulder_press  wrist height: bottom {sp.bottom_height:g} / start {sp.start_height:g} / top {sp.top_height:g} / "
        f"top exit {sp.top_exit_height:g} sw | elbow >= {sp.elbow_extension:g} at top, <= {sp.bottom_elbow_angle:g} at bottom",
    ]
    return lines


def trace_lines(frames: list) -> list[str]:
    t0 = frames[0].timestamp if frames else 0.0
    lines = [f"{'t(s)':>7s} {'sid':>3s} {'pose':22s} {'L_raise':>8s} {'L_elbow':>8s} {'L_h':>7s} "
             f"{'R_raise':>8s} {'R_elbow':>8s} {'R_h':>7s} {'L_v':>7s} {'R_v':>7s}"]
    last_reason = None
    for f in frames:
        reason = f.pose.reason.value
        if not f.pose_valid:
            if reason != last_reason:
                lines.append(f"{f.timestamp - t0:7.3f} {f.subject_id:3d} {reason}")
            last_reason = reason
            continue
        last_reason = reason
        left, right = f.features.left, f.features.right

        def v(arm, name, digits=1):
            value = getattr(arm, name)
            return f"{value:.{digits}f}" if math.isfinite(value) else "--"

        lines.append(f"{f.timestamp - t0:7.3f} {f.subject_id:3d} {reason:22s} {v(left, 'raise_angle'):>8s} "
                     f"{v(left, 'elbow_angle'):>8s} {v(left, 'wrist_height', 2):>7s} {v(right, 'raise_angle'):>8s} "
                     f"{v(right, 'elbow_angle'):>8s} {v(right, 'wrist_height', 2):>7s} "
                     f"{v(left, 'raise_velocity'):>7s} {v(right, 'raise_velocity'):>7s}")
    return lines


def _shade_invalid(ax, t: np.ndarray, valid: np.ndarray) -> None:
    start = None
    for i in range(len(t)):
        if not valid[i] and start is None:
            start = t[i]
        elif valid[i] and start is not None:
            ax.axvspan(start, t[i], color="#d62728", alpha=0.07, lw=0)
            start = None
    if start is not None:
        ax.axvspan(start, t[-1], color="#d62728", alpha=0.07, lw=0)


def _thresholds(ax, items) -> None:
    for value, name in items:
        ax.axhline(value, ls="--", lw=0.8, color="#555555")
        ax.annotate(f" {name} {value:g}", (0, value), xycoords=("axes fraction", "data"), va="bottom", fontsize=7,
                    color="#555555")


def plot_curves(path_out: Path, frames: list, config) -> None:
    """把重放得到的特征画成曲线，叠上当前的动作阈值。红色竖带表示那段姿态不可用。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([f.timestamp for f in frames], dtype=float)
    t -= t[0]
    valid = np.array([f.pose_valid for f in frames])

    def series(side: str, metric: str) -> np.ndarray:
        return np.array([getattr(getattr(f.features, side), metric) if getattr(f.features, side).valid else np.nan
                         for f in frames], dtype=float)

    panels = (("raise angle (deg)", "raise_angle"), ("elbow angle (deg)", "elbow_angle"),
              ("wrist height (shoulder widths)", "wrist_height"), ("raise velocity (deg/s)", "raise_velocity"),
              ("wrist height velocity (sw/s)", "wrist_height_velocity"))
    colors = {"left": "#1f77b4", "right": "#d62728"}
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(14, 15))
    for ax, (label, metric) in zip(axes, panels):
        for side in ("left", "right"):
            ax.plot(t, series(side, metric), color=colors[side], lw=1.3, label=side)
        _shade_invalid(ax, t, valid)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    lr, sp = config.lateral_raise, config.shoulder_press
    _thresholds(axes[0], [(lr.return_angle, "return"), (lr.start_angle, "start"), (lr.top_exit_angle, "top exit"),
                          (lr.top_angle, "top")])
    _thresholds(axes[1], [(sp.bottom_elbow_angle, "press bottom"), (sp.elbow_extension, "press top")])
    _thresholds(axes[2], [(sp.bottom_height, "press bottom"), (sp.start_height, "press start"),
                          (sp.top_exit_height, "press top exit"), (sp.top_height, "press top")])
    head_top = np.array([f.features.head_top_height if f.pose_valid else np.nan for f in frames], dtype=float)
    axes[2].plot(t, head_top, color="#2ca02c", lw=0.9, ls=":", label="head top (estimate)")

    gaps = np.diff(t) * 1000.0
    axes[5].plot(t[1:], gaps, color="#444444", lw=1.0, label="frame gap")
    # 纵轴从 0 起：否则时间戳末位的舍入抖动会被自动缩放成一排锯齿，反而看不出真实的丢帧和卡顿
    axes[5].set_ylim(0, max(60.0, 3.0 * float(np.median(gaps))))
    axes[5].axhline(1000.0 / 30.0, color="#888888", ls=":", lw=1, label="1/30 s")
    axes[5].set_ylabel("frame gap (ms)")
    axes[5].set_xlabel("time (s)     red bands = pose invalid")
    axes[5].grid(True, alpha=0.25)
    axes[5].legend(loc="upper right", fontsize=8)
    fig.suptitle("Feature curves from recorded keypoints, replayed with real timestamps")
    fig.tight_layout()
    path_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_out, dpi=110)
    plt.close(fig)


def replay_exercise(frames: list, config, name: str) -> list[str]:
    """把重放得到的特征喂给动作识别器，报告计了几次、每一次在什么时候，以及每一次为什么没计数。"""
    from collections import Counter

    from exercise_manager import ExerciseManager
    from exercises.base import ARM_FAILURES

    manager = ExerciseManager(config)
    manager.start_exercise(name)
    t0 = frames[0].timestamp if frames else 0.0
    lines: list[str] = []
    arm_failures: Counter = Counter()
    rejects: list[tuple[float, str]] = []
    previous = {"left": None, "right": None}
    for f in frames:
        for event in manager.process(f.features):
            lines.append(f"  REP {event.rep_count:2d}   t = {event.start_ts - t0:7.2f} -> {event.end_ts - t0:7.2f} s   "
                         f"top at {event.top_ts - t0:7.2f}   duration {event.end_ts - event.start_ts:.2f} s")
        state = manager.state()
        for side in ("left", "right"):
            reason = state[f"{side}_reason"]
            if reason != previous[side]:
                if reason in ARM_FAILURES:
                    arm_failures[(side, reason)] += 1
                previous[side] = reason
        reason = state["reason"]
        # 协调器在每一轮开始时会把结论清空，所以「和上一条不同」就代表新的一次作废
        if reason not in ("", "COUNTED") and (not rejects or rejects[-1][1] != reason):
            rejects.append((f.timestamp - t0, reason))
    lines.insert(0, f"exercise {name}: counted {manager.state()['rep_count']} rep(s) over "
                    f"{frames[-1].timestamp - t0:.1f} s")
    if arm_failures:
        lines.append("  arm-level abandons: " + ", ".join(f"{side} {reason} x{count}"
                                                          for (side, reason), count in sorted(arm_failures.items())))
    if rejects:
        shown = ", ".join(f"{reason} @ {t:.1f}s" for t, reason in rejects[:30])
        more = "" if len(rejects) <= 30 else f", ... ({len(rejects)} in total)"
        lines.append(f"  bilateral rejects ({len(rejects)}): {shown}{more}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording")
    parser.add_argument("--params", help="参数文件（默认 backend/params.json）")
    parser.add_argument("--plot", nargs="?", const="", help="画角度 / 速度 / 位置曲线，可指定输出图片路径")
    parser.add_argument("--trace", action="store_true", help="逐帧打印特征")
    parser.add_argument("--exercise", choices=sorted(RECOGNIZERS), help="同时重跑动作识别器，报告计数和每次没计数的原因")
    args = parser.parse_args()

    config = load_config(Path(args.params)) if args.params else load_config()
    header, records = read_recording(args.recording)
    frames = replay_records(header, records, config)
    for line in summary_lines(header, records, frames, config, args.recording):
        print(line)
    if args.trace:
        print()
        for line in trace_lines(frames):
            print(line)
    if args.exercise:
        print()
        for line in replay_exercise(frames, config, args.exercise):
            print(line)
    if args.plot is not None:
        output = Path(args.plot) if args.plot else Path(args.recording).with_suffix(".png")
        plot_curves(output, frames, config)
        print(f"\ncurves -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
