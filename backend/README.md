# AI 健身镜 · 后端

完全本地运行：浏览器摄像头 → WebSocket 发帧 → YOLO11n-Pose 出 COCO 17 个关键点 → 人体局部坐标 → 运动特征 →
动作状态机 → 自动计数。本文档只覆盖后端（`backend/` 目录）；网页在上一级的 `index.html`，健身镜的前端逻辑在 `mirror.js`。

## 当前状态

| 层 | 内容 | 状态 |
|---|---|---|
| 第一层 | 关键点 → 人体局部坐标、姿态有效性、与帧率无关的平滑 | 完成，真实摄像头验证通过（2026-11-28） |
| 第二层 | 局部坐标 → 肘角、抬举角、手腕 / 肘 / 耳朵高度、横向外展、速度 | 完成，真实摄像头验证通过（2026-11-28） |
| 第三、四层 | 手臂状态机、双侧协调器、侧平举、推肩 | 完成，两个动作都做过真人实时计数测试；2026-12-12 的修复与放宽只做了离线回放，未真人验证 |
| 服务 | FastAPI + WebSocket、模型预加载、最新帧优先、单会话、故障隔离 | 完成 |
| 网页 | 健身镜视图、骨架叠加、计数器、组流程、可靠性看门狗 | 完成；最近一批改动未真人验证 |

识别准确率、速度、已知问题和下一步见 `docs/交接文档_2026-12-05.md`。

## 参数

`config.py` 里是内置默认值，按动作定义和粗略人体比例定的，每项都有注释。**调参不要改 `config.py`，改 `params.json`**，它覆盖默认值：

```bash
python config.py > params.json      # 导出当前生效的完整参数，再按需修改
python config.py --defaults         # 只看内置默认值
```

- 服务在启动时读代码和 `params.json`，改完要重启。
- `params.json` 里写错的字段名会直接报错，不会悄悄失效。
- 测试用的是内置默认值，所以改 `params.json` 不会让测试失败；`tests/test_params_file.py` 专门守着 `params.json` 里的几条约束（例如「到顶的线必须高于离顶的线」）。

## 目录

```
backend/
├── main.py                   FastAPI 入口：托管网页、健康检查 /api/health、WebSocket /ws
├── ws_session.py             一个健身镜会话：帧槽、推理线程、训练状态、命令与事件
├── model_service.py          模型的加载、预热、推理串行与耗时统计
├── frame_protocol.py         前后端帧头的编解码与校验
├── config.py                 全部可调参数的默认值；params.json 覆盖
├── params.json               线上生效的覆盖值（调参改这里）
├── diagnostics.py            诊断日志：每帧一行数值，放 logs/，自动清理
├── pose_processor.py         第一层；还包含 YOLO 封装 PoseEstimator
├── exercise_features.py      第二层
├── pipeline.py               选主体 → 坐标 → 特征，调试工具和服务共用
├── recording.py              关键点时间序列的录制与读取
├── exercises/
│   ├── base.py               统一接口 + 单臂状态机（滞回、连续确认、计数锁、丢点容错、时长约束）
│   ├── lateral_raise.py      哑铃侧平举
│   └── shoulder_press.py     哑铃推肩
├── bilateral_coordinator.py  双侧协调器：两臂都完成且同步，才计一次
├── exercise_manager.py       入口：选动作、开始 / 暂停 / 恢复 / 停止，产生 RepEvent
├── tools/
│   ├── feature_debug.py        真实摄像头测试：骨架叠加、中文引导、实时计数、录制
│   ├── replay.py               回放录制、打印统计、画曲线、重跑识别器
│   ├── measure_inference.py    推理耗时与输入尺寸测量
│   ├── make_demo_recording.py  生成合成录制（不需要摄像头）
│   └── wait_ready.py           启动脚本用：等服务就绪
├── tests/                    unittest（不需要 pytest）
├── models/yolo11n-pose.pt
├── measurements/             测量结果
└── recordings/               合成示例 demo_synthetic；真人录像不随仓库发布
```

下面的命令都在 `backend/` 目录下运行。

## 测试

```bash
python -m unittest discover -s tests -t .
```

2026-12-13 实跑：**128 项全过**，约 1 分钟。`test_server_live.py` 会加载真实模型、起一个随机端口的服务、用真实的 WebSocket 客户端走完整流程；其余测试不需要模型。输出里出现的 `OSError: disk full` 是故障隔离测试故意制造的，不是失败。

覆盖：坐标与特征、录制回放往返、两个动作的状态机场景（完整动作、半程、幅度不足、只抬不放、过快、过慢、不同步、单臂、丢点、离场、抖动、单帧异常、两个动作互不误计）、帧协议、会话状态与命令保护、最新帧优先、诊断日志写不进去时的故障隔离、`params.json` 的约束。

## 真实摄像头测试

```bash
python tools/feature_debug.py --exercise lateral_raise --guided-reps --record recordings/check.jsonl
```

先等你就位（头、双肩、自然下垂的手臂都在画面里并稳住 2 秒），然后自动开始计数，按画面底部的中文提示做动作。
每计一次屏幕正中闪「第 N 次」，右侧一栏显示两臂状态和没计数的原因。按键：`q` 退出，`m` 切换镜像，
`r` 重置，`p` 打印数值，空格停止计数。把 `--guided-reps` 换成 `--guided` 是特征验证流程（9 个静止姿势）。
`--snapshot-dir 目录` 可以每隔几秒存一张画面，用于逐帧检查；画面只存在你指定的本地目录。

## 回放

```bash
python tools/replay.py recordings/demo_synthetic.jsonl --plot
```

回放用录制时的真实时间戳，结果和实时一致；会列出每一次计数的时间和每一次没计数的原因。
`--plot` 把角度、速度、位置曲线存成同目录同名的 `.png`，`--trace` 逐帧打印，`--params 别的参数.json` 换一套参数重跑。
仓库里只有合成示例 `demo_synthetic.jsonl`（`python tools/make_demo_recording.py` 可重新生成）；录自己的录像时，文件默认不会被 git 跟踪。

## 动作是怎么判定的

判定依据是**动作本身的定义**，不为了迁就不规范的实测动作而放宽。2026-12-12 按「宁可多记别漏记」的要求整体放宽了一轮
（见交接文档 5.4），代价是没做满的半程动作有可能被记；想收紧，改 `params.json` 即可，代码不用动。

下面写的是 `config.py` 的内置默认值，括号里是对应的参数名。

**侧平举**：上臂从身体两侧展开，手腕抬到肩部高度，再回落。几个条件互相印证：
- 手腕到达肩部高度附近（相对肩线不低于 −0.35 个肩宽，`top_wrist_height_min`）
- 肘和腕在同一水平面（高度差不超过 0.30 个肩宽，`top_elbow_wrist_level`）
- 上臂接近水平（抬举角 ≥ 70°，`top_angle`），而且在身体外侧（手腕外展 ≥ 0.50 个肩宽，`top_min_wrist_outward`）

**推肩**：手腕从肩旁（肘弯着）向上推，推过头顶、肘伸直，再回到肩旁。
- 手腕高过耳朵
- 肘的高度至少到肩线
- 肘伸直（肘角 ≥ 140°，`elbow_extension`，而且肘角必须可信）
- 手腕高度 ≥ 1.2 个肩宽（`top_height`，兜底：前臂朝向镜头时手腕会「看着很低」）

**时序**：一次计数在动作**完成**的那一刻触发——两臂都回到起始位置并稳住 `bottom_confirm_time`（默认 0.15 秒）。
在顶点停多久都不计数；不回到起始位置，下一次不会开始（计数锁）。一臂先完成时等另一臂，超过同步窗口
（`bilateral_sync_window`，默认 1 秒）作废；打开 `timing.single_arm_counts` 后，一臂完整做完就算一次。
任何状态切换都要求条件连续满足一段时间，单帧异常切不了状态；帧来得慢时（间隔已经不短于要确认的时长），
条件在第一帧就算确认。已经到顶之后手臂看不见了（人还在画面里，只是手放出画面），丢满容错时间按做完算。

## 实测数据（2026-11-28，供校准参考）

阈值此后按 2026-12-12 的回放放宽过，下表只作校准参考。

| 姿势 | 实测 |
|---|---|
| 手臂自然下垂 | 抬举角 7–17°，手腕高度 −1.3 ~ −1.5，肘角 166–175° |
| 侧平举到顶 | 抬举角 73–81°，手腕高度 −0.31 ~ +0.03 |
| 推肩起始 | 手腕高度 0.5–0.9，肘角 80–122° |
| 推肩顶点 | 手腕高度 1.4–2.0，肘高 0.6–1.05，肘角 142–171° |
| 耳朵相对肩线 | 0.54（±0.07） |
| 前臂投影短于 0.6 个肩宽 | 肘角逐帧跳 12–30°，不可信 |

## 设计上的几个要点

- **左右**：COCO 的「左」是人体解剖左，正对摄像头时落在画面右侧。后端始终处理未镜像的原始帧。
- **纵轴有两级来源**：髋在画面里用「肩中点 → 髋中点」；坐姿时髋不在画面里，退回到「垂直于肩线」。
- **选人**：输出按置信度排序、不分远近，由主体跟踪取框最大的那个（离镜头最近），背景里的人物照片不会被选中。
- **时间戳**：动作计时一律用浏览器抓帧时的时间戳，Python 时钟只用于排队和帧率。
- **JSON 里不出现 NaN**：无效值一律输出 `null`。

## 录制格式

JSON Lines，第一行是 header，之后每行一帧：`t`（单调时钟）、`wall`（Unix 时间）、`subject_id`、
`subject_confidence`、`keypoints`（17 × x, y, 置信度；没检测到人时为 null）、`bbox`、`valid` / `reason`、
`frame`（肩中点、髋中点、两个轴、肩宽、躯干长、纵轴来源）。header 里记着录制时生效的姿态参数和模型路径。
录制内容里没有画面，只有关键点。

## 推理性能（本机实测）

2026-11-28，CPU 版 torch，存档在 `measurements/inference_cpu.json`：`import torch` ≈ 1.8 秒、首次推理 ≈ 2.1–2.6 秒
（都是一次性的），预热后稳态 25–47 毫秒/帧，随系统负载浮动。服务必须在启动时完成预热（`PoseEstimator.warmup()`）之后才报告就绪。

2026-12-12 复测，空画面一帧：

| 状态 | 一帧耗时 |
|---|---|
| 插电，CPU | 约 43 ms |
| 笔记本用电池（「平衡」电源计划） | 约 190 ms；真画面下 p50 360～610 ms |
| 插电，GPU（RTX 4060 Laptop） | 10 ms，最慢 14 ms |

用电池时慢是因为系统省电策略压低了 CPU 频率，和线程数无关。用 GPU：把 `params.json` 里 `pose.device` 改成 `"cuda"`，
用 CUDA 版 PyTorch 的环境启动；这条路径只做过计时，没有在线上验证过。

测量脚本：`python tools/measure_inference.py --json measurements/inference_cpu.json`。
