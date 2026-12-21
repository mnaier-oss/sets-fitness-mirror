# SETS · 训练计数器 + AI 健身镜

SETS 是一个纯本地运行的极简训练计数网页：主页定好「几组、每组几个」，做完一组点一下。其中带一面「AI 健身镜」——对着摄像头做哑铃动作，本地 Python 后端默认用 YOLO11n-Pose 识别人体关键点、判断动作、自动数次数；数够一组就自动记一组，接着数下一组。

摄像头画面只在这台电脑上处理：后端不保存图像，训练记录只存在浏览器里，训练过程无需连接云端。

[下载 SETS V2.5 应用包（ZIP）](https://github.com/mnaier-oss/sets-fitness-mirror/releases/download/V2.5/SETS-V2.5.zip) · [版本说明](https://github.com/mnaier-oss/sets-fitness-mirror/releases/tag/V2.5) · [维护日志](CHANGELOG.md) · [快速开始](#快速开始)

https://github.com/user-attachments/assets/48ca4a78-9ff2-4769-98b0-2503f59f0188

**《最后一次》** · 24 秒动漫宣传片 · [下载 1080p（41.5 MB）](https://github.com/mnaier-oss/sets-fitness-mirror/releases/download/v2.0.0/SETS-Anime-v3.mp4) · [下载 720p（12.2 MB）](https://github.com/mnaier-oss/sets-fitness-mirror/releases/download/v2.0.0/SETS-Anime-v3-720p.mp4)

片中为动画演示。实际使用时，健身镜通过本机摄像头识别动作。

> **V2.5** 支持两项预设和自定义往返动作示教。[查看示教步骤和维护记录](CHANGELOG.md)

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

默认使用 CPU。Windows 用户也可安装支持 CUDA 的 PyTorch，从 [Ultralytics 官方权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-pose.pt) 下载 `yolo26x-pose.pt`，放入 `backend/models/` 后运行 `启动动作学习-GPU.bat`。该脚本使用当前环境的 Python，可通过 SETS_GPU_PYTHON 指定解释器路径。GPU 地址为 http://127.0.0.1:8773/ 。不同端口的浏览器数据彼此独立。

### 动作示教

1. 打开 AI 健身镜，选择「动作示教」，设置 5、8 或 12 秒准备时间。
2. 点击「开始示范」，摆好每次动作开始时的姿势。手可以举在肩旁。停稳半秒，看到「起势已锁定」再动。
3. 完整往返 4 次，每次回到起势。再做第 5 次核对，结束时稍停。
4. 学会后点击「开始自动计数」。如首次起势定位有误，可在收集到第一轮前点「重选起势」。

## 预设动作如何计数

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

- 动作按定义判定，不为了迁就不标准的动作放宽阈值。阈值集中在 `backend/params.json`。
- 所有时间约束按真实时间戳计算，不按帧数。帧率过低时仍可能错过短暂动作。
- 后端只保留最新一帧，处理不过来就丢旧帧，不会越积越多。
- 同一时刻只允许一个健身镜会话。

示教会从多次往返中学习运动轨迹，比较候选表示与约束，再用一次新动作核对计数。预设动作继续采用原来的识别规则。

## 已知限制

- 示教模板仅在当前连接有效。优先使用机位固定、关节可见的完整往返动作。新示教提示以中文显示。
- 帧率很低（例如电池供电）时会整段漏记；放宽参数后，没做满的半程动作有可能被记。
- 直接打开健身镜会沿用当前训练或主页计划。切换计划动作后需要重新选择识别动作。
- 用时累计手动训练页的可见时间和健身镜自动计数时间，暂停、等待选择动作和结束动画不计入健身镜用时。
- 最后一组在达到目标时立即记录。结束命令失败时，下一轮需重新连接。避免在多个页面同时编辑同一份训练。

## 隐私

- 摄像头画面只在浏览器和本机后端之间传输，后端不保存任何图像。
- 默认关闭逐帧诊断。遮脸只改变屏幕预览，旁人可能入镜。暂停时预览继续，关闭健身镜会释放摄像头。
- 训练计划和进度只存在浏览器的 `localStorage`。

## 许可

本仓库以 **GNU Affero General Public License v3.0** 授权，全文见 [LICENSE](LICENSE)；提交到本仓库的贡献默认按同一许可授权。

之所以是 AGPL，是因为用到的 YOLO11n-Pose 权重和 `ultralytics` 库本身就是 AGPL-3.0。按其条款，把它们用于分发的软件或网络服务时，要么整个项目以 AGPL 开源，要么购买 Ultralytics 的企业授权。

随仓库附带的第三方组件（模型权重、动画引擎、字体）及其许可全文，见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。

---

## English

**SETS** is a local-first workout counter with an optional AI mirror. Plan your sets on the home page and tap after each one, or open the mirror, do dumbbell exercises in front of your webcam, and let a local Python backend count your reps with YOLO11n-Pose. Nothing leaves the machine: the backend stores no images, and your progress stays in the browser's `localStorage`.

- Two presets plus guided learning for repeated out-and-back movements. The learned template lasts for the current connection. New teaching prompts are in Chinese.
- **Counter only:** open `index.html` in a browser.
- **Mirror:** `python -m pip install -r backend/requirements.txt`, then `cd backend && python main.py` and open `http://127.0.0.1:8765/`. On Windows, double-click `启动本地服务.bat`.
- **License:** AGPL-3.0. The bundled YOLO11n-Pose weights and the `ultralytics` package are AGPL-3.0 as well; see `THIRD-PARTY-NOTICES.md`.

The main interface supports six languages. Documentation is primarily in Chinese.
