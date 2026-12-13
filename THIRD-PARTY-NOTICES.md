# 第三方组件与许可

本仓库以 GNU AGPL-3.0 授权，全文见根目录的 `LICENSE`。仓库内随附了下列第三方成果，它们各自适用的许可不因本仓库的许可而改变。

## 随仓库分发的文件

| 组件 | 所在位置 | 许可 | 版权声明 |
|---|---|---|---|
| YOLO11n-Pose 预训练权重（Ultralytics） | `backend/models/yolo11n-pose.pt` | AGPL-3.0 | Ultralytics |
| Framer Motion（`framer-motion/dom` 的 IIFE 构建） | `index.html` 内联；`设计实验-字体与动效/motion.iife.js` | MIT | Copyright (c) 2018 Framer B.V. |
| Inter（正文用的小字号切面，以及 Inter Display 子集） | `index.html` 内嵌；`设计实验-字体与动效/inter.woff2` | SIL OFL 1.1 | Copyright 2016 The Inter Project Authors |
| Inter Tight | `设计实验-字体与动效/intertight.woff2` | SIL OFL 1.1 | Copyright 2022 The Inter Project Authors |
| DM Sans | `设计实验-字体与动效/dmsans.woff2` | SIL OFL 1.1 | Copyright 2014 The DM Sans Project Authors |
| Geist | `设计实验-字体与动效/geist.woff2` | SIL OFL 1.1 | Copyright 2024 The Geist Project Authors |
| Manrope | `设计实验-字体与动效/manrope.woff2` | SIL OFL 1.1 | Copyright 2019 The Manrope Project Authors |

许可全文：

- GNU AGPL-3.0（本项目，以及模型权重）：`LICENSE`
- MIT（Framer Motion）：`licenses/MIT-Framer-Motion.txt`
- SIL Open Font License 1.1（上表各字体）：`licenses/OFL-1.1.txt`

字体软件依 OFL 1.1 提供。`index.html` 内嵌的两个字体文件是 Inter 的子集（只保留页面用到的字符），字体本身仍按 OFL 授权，与本仓库的 AGPL 无关。

各项目主页：

- Framer Motion：https://github.com/motiondivision/motion
- Inter：https://github.com/rsms/inter
- Inter Tight：https://github.com/rsms/inter-tight
- DM Sans：https://github.com/googlefonts/dm-fonts
- Geist：https://github.com/vercel/geist-font
- Manrope：https://github.com/sharanda/manrope
- Ultralytics：https://github.com/ultralytics/ultralytics

## 通过 pip 安装的依赖（不随仓库分发）

`ultralytics`（AGPL-3.0）、`torch` / `torchvision`、`opencv-python`、`numpy`、`fastapi`（MIT）、`uvicorn`（BSD-3-Clause）、`websockets`（BSD-3-Clause）、`matplotlib`。许可条款以各自发行包内附的文件为准。

Ultralytics 的软件和模型权重（包括本项目使用的 YOLO11n-Pose）都以 AGPL-3.0 授权。按其条款，把它用于分发的软件或网络服务时，要么整个项目以 AGPL 开源，要么购买 Ultralytics 的企业授权，说明见 https://www.ultralytics.com/license 。
