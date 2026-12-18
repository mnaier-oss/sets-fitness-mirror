# SETS · 训练计数器 + AI 健身镜

SETS 是一个纯本地运行的极简训练计数网页：主页定好「几组、每组几个」，做完一组点一下。其中带一面「AI 健身镜」——对着摄像头做哑铃动作，本地 Python 后端用 YOLO11n-Pose 识别人体关键点、判断动作、自动数次数；数够一组就自动记一组，接着数下一组。

摄像头画面只在这台电脑上处理：后端不保存图像，训练记录只存在浏览器里，整条链路不联网。

[下载 SETS v2.1.0 完整项目（ZIP）](https://github.com/mnaier-oss/sets-fitness-mirror/releases/download/v2.1.0/SETS-v2.1.0.zip) · [版本说明](https://github.com/mnaier-oss/sets-fitness-mirror/releases/tag/v2.1.0) · [维护日志](CHANGELOG.md) · [快速开始](#快速开始)

https://github.com/user-attachments/assets/48ca4a78-9ff2-4769-98b0-2503f59f0188

**《最后一次》** · 24 秒动漫宣传片 · [下载 1080p（41.5 MB）](https://github.com/mnaier-oss/sets-fitness-mirror/releases/download/v2.0.0/SETS-Anime-v3.mp4) · [下载 720p（12.2 MB）](https://github.com/mnaier-oss/sets-fitness-mirror/releases/download/v2.0.0/SETS-Anime-v3-720p.mp4)

片中为动画演示。实际使用时，健身镜通过本机摄像头识别动作。

| 主页 | 训练中 |
|:---:|:---:|
| ![主页](screenshots/05-home-desktop.png) | ![训练中](screenshots/04-training-desktop.png) |

> **状态为实验性。** 支持哑铃侧平举和推肩。当前默认要求双臂完成，若需要单臂容错，可将 backend/params.json 中的 single_arm_counts 改为 true 后重启。旧版容错参数的离线回放漏记 42/649，不能代表当前配置的准确率，仍需真人验证。

## 功能

**界面语言**

首页顶部的地球按钮可切换简体中文、英语、日语、俄语、西班牙语和阿拉伯语。首次打开时按浏览器偏好选择语言，之后记住手动选择。切换语言会保留训练进度和自定义动作名称。

**训练计数器（不需要后端）**

- 主页一个大数字：「已完成组数 / 总组数」。点右边的数字改总组数，双击左边的数字设「每组几个」。
- 可以建自定义计划：按动作设组数和次数，做完一个动作自动切到下一个。
- 手动点「完成一组」，可以撤销；进度存在浏览器的 `localStorage` 里。

**AI 健身镜（需要本地后端）**

- 打开后在画面上叠加骨架；选好动作、点「开始自动计数」，之后每个有效动作计一次。
- 到达目标次数自动记一组，不停顿，直接数下一组。镜子里完成的组数和主页共用同一份进度。
- 模型没就绪、断线、超时都有明确提示；后端出一次异常不会让会话「连接还在、但不再工作」。

## 快速开始

下载后先解压整个项目。只用计数器无需安装依赖，使用 AI 健身镜还需按下方说明配置 Python 环境。

### 只用计数器

用浏览器打开 `index.html` 即可，不需要安装任何东西。

### 用 AI 健身镜

需要 Python 3.10（开发时用的是 3.10.11）和一个摄像头。

```bash
python -m pip install -r backend/requirements.txt
```

Windows 下双击 **`启动本地服务.bat`**，它会启动服务、等模型就绪，然后打开页面。其他系统手动启动：

```bash
cd backend
python main.py            # 然后打开 http://127.0.0.1:8765/
```

打开主页 → 进入健身镜 → 允许使用摄像头 → 选动作 → 「开始自动计数」。建议插电使用：笔记本用电池时，系统的省电策略可能让识别慢好几倍。

CPU 就能跑。想用显卡，把 `backend/params.json` 里的 `pose.device` 改成 `"cuda"`，并用 CUDA 版 PyTorch 启动；这条路径目前只做过计时，没有在线上验证过。

## 测试

```bash
# 后端：会加载真实模型，并自己起一个随机端口的服务做在线测试
cd backend && python -m unittest discover -s tests -t .

# 前端：需要 Node.js（开发时用的是 v24），不用浏览器——假 DOM、假摄像头、假 WebSocket
node --test test_mirror_reliability.mjs
```

## 目录

```
index.html            训练计数器 + 健身镜视图（样式和主逻辑都在这一个文件里）
mirror.js             健身镜逻辑：摄像头、WebSocket、计数器、组流程
mirror.css            健身镜样式
backend/
  main.py             FastAPI 入口：托管网页、健康检查、WebSocket /ws
  ws_session.py       一个健身镜会话的状态机
  model_service.py    YOLO11n-Pose 的加载、预热与推理
  pose_processor.py   关键点 → 身体局部坐标
  exercise_features.py  身体局部坐标 → 运动特征
  pipeline.py         选主体 → 坐标 → 特征
  exercises/          每个动作一套规则；单臂状态机在 base.py
  bilateral_coordinator.py   两臂协调
  exercise_manager.py        选动作、开始 / 暂停 / 结束，产生计数事件
  config.py           全部参数的默认值；用 params.json 覆盖，不必改代码
  diagnostics.py      诊断日志（只有数值）
  tools/              摄像头调试、录像回放、推理计时
  tests/
  models/             yolo11n-pose.pt
  recordings/         合成示例录像
docs/                 开发过程中的状态报告与交接文档
screenshots/
设计实验-字体与动效/    字体与动效的实验页面，不被主页面引用
```

## 它是怎么工作的

```
浏览器摄像头 → 定时取一帧 → JPEG → WebSocket
  → YOLO11n-Pose（17 个 COCO 关键点）
  → 以肩中点为原点的身体局部坐标（单位：肩宽）
  → 肘角、抬举角、手腕高度、速度等特征
  → 每条手臂一个状态机：底部 → 上升 → 顶峰 → 下落 → 完成
  → 两臂协调：都完成、时间对得上，才计一次
  → rep_completed 事件 → 前端计数
```

几个设计上的选择：

- 动作按定义判定，不为了迁就不标准的动作放宽阈值。阈值集中在 `backend/params.json`，每项都有注释。
- 所有时间约束按真实时间戳计算，不按帧数，所以帧率变化不影响判定。
- 后端只保留最新一帧，处理不过来就丢旧帧，不会越积越多。
- 同一时刻只允许一个健身镜会话。

产品逻辑、验证到什么程度、有哪些已知问题，见 [docs/交接文档_2026-12-05.md](docs/交接文档_2026-12-05.md)；算法与前后端协议的逐项说明，见 [docs/开发状态_2026-12-04.md](docs/开发状态_2026-12-04.md)；后端细节见 [backend/README.md](backend/README.md)。

## 调参与录像回放

下面的命令都在 `backend/` 目录下运行。

- **改阈值**：编辑 `params.json`，重启服务生效。`python config.py` 会打印当前生效的全部参数。
- **录一段自己的关键点录像**，同时实时看特征：`python tools/feature_debug.py --record recordings/check.jsonl`。
- **回放并重跑识别器**：`python tools/replay.py recordings/demo_synthetic.jsonl --plot`。Windows 下也可以把录像文件拖到 `回放录制.bat` 上。

仓库里只有一份合成示例 `demo_synthetic.jsonl`。真人录像不随仓库发布，`backend/recordings/` 下新录的文件默认也不会被 git 跟踪。

## 已知限制

- 只支持两个动作；阈值按一个人调，换人、换机位很可能要重新调参。
- 帧率很低（例如电池供电）时会整段漏记；放宽参数后，没做满的半程动作有可能被记。
- 直接打开健身镜会沿用当前训练或主页计划。切换计划动作后需要重新选择识别动作。
- 用时累计手动训练页的可见时间和健身镜自动计数时间，暂停、等待选择动作和结束动画不计入健身镜用时。
- 最后一组在达到目标时立即记录。结束命令失败时，下一轮需重新连接。避免在多个页面同时编辑同一份训练。

## 隐私

- 摄像头画面只在浏览器和本机后端之间传输，后端不保存任何图像。
- 后端不记训练记录。诊断日志 `backend/logs/trace_*.jsonl` 只有数值，最多 30 份、保留 7 天，自动清理，并且不进仓库。
- 训练计划和进度只存在浏览器的 `localStorage`。

## 许可

本仓库以 **GNU Affero General Public License v3.0** 授权，全文见 [LICENSE](LICENSE)；提交到本仓库的贡献默认按同一许可授权。

之所以是 AGPL，是因为用到的 YOLO11n-Pose 权重和 `ultralytics` 库本身就是 AGPL-3.0。按其条款，把它们用于分发的软件或网络服务时，要么整个项目以 AGPL 开源，要么购买 Ultralytics 的企业授权。

随仓库附带的第三方组件（模型权重、动画引擎、字体）及其许可全文，见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。

---

## English

**SETS** is a local-first workout counter with an optional AI mirror. Plan your sets on the home page and tap after each one, or open the mirror, do dumbbell exercises in front of your webcam, and let a local Python backend count your reps with YOLO11n-Pose. Nothing leaves the machine: the backend stores no images, and your progress stays in the browser's `localStorage`.

- **Status:** experimental. Only the dumbbell lateral raise and shoulder press are supported; the thresholds were tuned on one person, and the latest changes have only been validated by offline replay.
- **Counter only:** open `index.html` in a browser.
- **Mirror:** `python -m pip install -r backend/requirements.txt`, then `cd backend && python main.py` and open `http://127.0.0.1:8765/`. On Windows, double-click `启动本地服务.bat`.
- **Tests:** `cd backend && python -m unittest discover -s tests -t .` and `node --test test_mirror_reliability.mjs`.
- **License:** AGPL-3.0. The bundled YOLO11n-Pose weights and the `ultralytics` package are AGPL-3.0 as well; see `THIRD-PARTY-NOTICES.md`.

The UI and the docs are in Chinese.
