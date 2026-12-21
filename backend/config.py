"""集中管理所有可调参数。

这里写的都是「第一版初始值」，只按人体比例和常识粗估，没有经过真人实验验证，不是标准动作阈值。
真实测试后请用 backend/params.json 覆盖，不要回头改这里的默认值：

    python config.py              打印当前生效的完整参数（已合并 params.json），可存成 params.json 再改
    python config.py --defaults   只打印内置默认值

params.json 里写错的字段名会直接报错，避免悄悄写错参数却以为生效了。
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
PARAMS_FILE = BACKEND_DIR / "params.json"
PROFILE_FILE = BACKEND_DIR / "profile.json"


@dataclass(frozen=True)
class PoseConfig:
    """YOLO 推理与人体局部坐标系。"""

    model_path: Path = BACKEND_DIR / "models" / "yolo11n-pose.pt"
    img_size: int = 640
    half: bool = False  # 仅在 GPU 上启用半精度
    device: str = "cpu"  # 默认使用 CPU，--gpu 可启用 CUDA
    box_confidence: float = 0.5  # 人体框的置信度下限
    keypoint_confidence: float = 0.5  # POSE_CONFIDENCE_THRESHOLD：单个关键点的置信度下限
    max_detections: int = 5  # 至多输出几个「人」（YOLO 的 max_det）。输出按置信度排序、不分远近，选谁由 SubjectTracker 决定：
    # 取框最大的（离镜头最近的）那个，背景里的人物照片不会被选中。设成 1 就只剩「置信度最高的」，照片会顶掉训练者
    nms_iou: float = 0.6
    inference_threads: int = 4  # 推理用几个处理器线程。实测（i7-13650HX）4 线程和 14 线程单帧耗时一样（约 34 ms），占用却只有三分之一

    # 坐标系有效性。髋在画面里时用「肩 → 髋」当躯干轴（最准）；坐姿时髋不在画面里，
    # 自动退回到「垂直于肩线」的方向（假设上躯干正对镜头、垂直于两肩连线）
    require_hips: bool = False  # true = 髋不可见时判姿态无效（站姿、要求最严格的场合）
    min_trunk_length_ratio: float = 0.09  # 躯干长 / 画面高度。用躯干长判断「离太远」：侧身只会让肩宽变窄，不会让躯干变短
    # 没有髋可用时：肩宽 / 画面宽度。低于它说明离得太远，或者检测到的其实是背景里的人物照片
    # （实测墙上挂画的「肩宽」约占画面宽度 12%，坐姿训练者在 1 米多远时约 20%）
    min_shoulder_width_ratio: float = 0.13
    min_shoulder_width_px: float = 4.0  # 肩宽的绝对下限，只用来挡住退化的检测结果
    min_shoulder_trunk_ratio: float = 0.40  # 肩宽 / 躯干长；正对时约 0.65，明显侧身后掉到 0.4 以下
    max_trunk_tilt_deg: float = 35.0  # 躯干轴偏离画面竖直方向的上限
    max_shoulder_trunk_angle_deg: float = 35.0  # 肩线与躯干轴偏离垂直的上限（扭身）
    max_shoulder_tilt_deg: float = 35.0  # 没有髋可用时：肩线偏离水平的上限

    # 关键点平滑。EMA_ALPHA 是参考帧间隔下的等效系数，内部换算成时间常数，帧率变了平滑程度不变
    ema_alpha: float = 0.5
    ema_reference_dt: float = 1.0 / 30.0
    ema_max_gap: float = 0.2  # 两帧间隔超过它就不拿旧坐标继续平滑，从当前帧重新起步


@dataclass(frozen=True)
class FeatureConfig:
    """运动特征。"""

    min_upper_arm_ratio: float = 0.25  # 上臂投影长度 / 肩宽。手臂正对镜头时投影缩成一点，角度就成了噪声
    # 前臂投影长度 / 肩宽，低于它肘角不可信。真实摄像头数据：短于 0.6 时肘角逐帧跳 12–30 度，长于 0.6 只跳 3 度
    min_forearm_ratio: float = 0.5
    velocity_ema_alpha: float = 0.4  # 速度再做一次轻度平滑，抑制差分放大出来的抖动
    velocity_reference_dt: float = 1.0 / 30.0
    max_velocity_dt: float = 0.3  # 两帧间隔超过它就不算速度（停顿之后的第一帧）
    head_top_above_ear: float = 0.45  # 头顶大约在耳朵上方 0.45 个肩宽（粗略人体比例，待校准）
    ear_height_default: float = 0.50  # 耳朵看不见时，耳朵相对肩线高度的兜底估计


@dataclass(frozen=True)
class TimingConfig:
    """状态机的时间约束，全部按真实时间戳计算，不按帧数。"""

    confirm_time: float = 0.08  # 状态切换条件要连续满足多久（一帧异常切不了状态）
    bottom_confirm_time: float = 0.15  # 计数锁：回到底部并稳住这么久，才允许开始下一次
    min_phase_duration: float = 0.10  # 「越过起步线」到「到达顶峰」的最短时间。只量动作的后半段，所以不能定高；
    # 真正防「快得不合常理」的是下面这条整个周期的最短时长
    min_rep_duration: float = 0.80  # 最短完整动作时间（过快不算）
    max_rep_duration: float = 10.0  # 最大动作周期时间（过慢、中途停住不算）
    top_hold_duration: float = 0.08  # 顶峰保持时间：顶峰条件连续满足多久才算到达顶峰
    bilateral_sync_window: float = 1.0  # 左右手臂允许的最大同步时间差
    single_arm_counts: bool = False  # 容错：一臂完整做完一次就算一次，另一臂没跟上不作废。默认关（要求两臂都做完）
    keypoint_loss_tolerance: float = 0.5  # 关键点丢失容错时间，超过就重置到安全状态


@dataclass(frozen=True)
class LateralRaiseConfig:
    """哑铃侧平举。抬举角：0° 手臂下垂，90° 向身体侧面展开，180° 举过头顶。

    顶峰按动作的定义来定：手腕到达肩部高度、上臂接近水平、在身体外侧。三个条件互相印证，
    不为了迁就不规范的实测动作而放宽——抬不到肩部高度的，本来就不算一次完整的侧平举。
    """

    return_angle: float = 35.0  # 回到底部的阈值
    start_angle: float = 50.0  # 离开底部、开始上举的阈值（和 return_angle 之间是滞回带）
    top_angle: float = 70.0  # 顶峰要求的抬举角下限
    top_exit_angle: float = 60.0  # 离开顶峰的抬举角
    top_wrist_height_min: float = -0.35  # 顶峰时手腕高度（相对肩线，单位肩宽）：不低于肩线太多，约 12 厘米以内
    top_wrist_height_max: float = 0.60  # 也不能高得离谱（高过肩线 20 厘米以上就是别的动作了）
    top_elbow_wrist_level: float = 0.30  # 顶峰时肘和腕要在同一水平面：高度差不超过这个值
    top_min_wrist_outward: float = 0.50  # 顶峰时手腕至少在自己的肩膀外侧这么远：是向侧面展开，不是往前举
    min_elbow_angle: float = 100.0  # 顶峰时肘角不能蜷得太厉害（肘角不可信时不检查）
    rise_velocity: float = 15.0  # 开始上举要求的最小角速度（度/秒）
    bottom_margin_from_rest: float = 15.0  # 校准后：回到底部的角度 = 静息抬举角 + 这个余量
    start_margin_from_return: float = 12.0


@dataclass(frozen=True)
class ShoulderPressConfig:
    """哑铃推肩。高度都相对肩线，单位是肩宽。

    顶峰按动作的定义来定：手腕高过耳朵、肘的高度至少到肩部、肘伸直。
    """

    bottom_height: float = 0.90  # 底部：手腕不高于这个值。起始姿势手腕大约在耳边偏下（实测 0.5–0.9）
    start_height: float = 0.95  # 离开底部、开始上推的阈值。紧贴底部线，才能量到接近完整的推起阶段
    top_height: float = 1.20  # 顶峰时手腕至少到的绝对高度：兜底防止前臂朝向镜头时手腕「看着很低」
    top_exit_height: float = 1.05  # 离开顶峰的阈值
    elbow_extension: float = 140.0  # 顶峰时肘角至少要伸展到这个程度
    bottom_elbow_angle: float = 135.0  # 底部时肘角要弯曲到这个值以内（仅在肘角可信时检查）
    max_wrist_offset: float = 1.2  # 手腕离自己肩膀的横向距离上限（底部和顶峰都要求在肩膀附近或正上方）
    rise_velocity: float = 0.15  # 开始上推要求的最小手腕上升速度（肩宽/秒）
    max_elbow_bend_rate: float = 30.0  # 上推过程中不允许肘角快速变小（度/秒）
    head_zone_tolerance: float = 0.10  # 顶峰时手腕不低于「估算头顶 - 这个容差」
    top_wrist_above_ear: float = 0.0  # 顶峰时手腕高度至少超过耳朵这么多（推肩的定义：推过头顶）
    top_min_elbow_height: float = 0.0  # 顶峰时肘的高度至少到肩线
    default_head_top_height: float = 0.95  # 耳朵和鼻子都看不见时，头顶高度的兜底估计
    bottom_margin_from_rest: float = 0.15  # 校准后：底部高度 = 校准的起始手腕高度 + 这个余量
    start_margin_from_bottom: float = 0.15


@dataclass(frozen=True)
class AppConfig:
    pose: PoseConfig = field(default_factory=PoseConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    lateral_raise: LateralRaiseConfig = field(default_factory=LateralRaiseConfig)
    shoulder_press: ShoulderPressConfig = field(default_factory=ShoulderPressConfig)
    server_host: str = "127.0.0.1"  # 只监听本机，不对局域网开放
    server_port: int = 8765


def _coerce(value: Any, sample: Any, name: str) -> Any:
    if isinstance(sample, bool):
        if not isinstance(value, bool):
            raise ValueError(f"参数 {name} 应为 true/false")
        return value
    if isinstance(sample, int):
        return int(value)
    if isinstance(sample, float):
        return float(value)
    if isinstance(sample, Path):
        return Path(value)
    return value


def _merge(target: Any, updates: dict[str, Any], prefix: str) -> None:
    known = {f.name: f for f in fields(target)}
    for key, value in updates.items():
        if key not in known:
            raise ValueError(f"未知参数 {prefix}{key}，可用字段：{', '.join(known)}")
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"参数 {prefix}{key} 应为一个对象")
            _merge(current, value, f"{prefix}{key}.")
        else:
            object.__setattr__(target, key, _coerce(value, current, f"{prefix}{key}"))


def load_config(path: Path | None = PARAMS_FILE) -> AppConfig:
    """内置默认值 + params.json 的覆盖。文件不存在就只用默认值。"""
    config = AppConfig()
    if path is not None and Path(path).is_file():
        try:
            updates = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} 不是合法的 JSON：{exc}") from None
        if not isinstance(updates, dict):
            raise ValueError(f"{path} 顶层应为一个对象")
        _merge(config, updates, "")
    return config


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    data = asdict(config)
    data["pose"]["model_path"] = str(config.pose.model_path)
    return data


if __name__ == "__main__":
    app_config = load_config(None) if "--defaults" in sys.argv else load_config()
    print(json.dumps(config_to_dict(app_config), ensure_ascii=False, indent=2))
