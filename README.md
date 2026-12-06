<img width="2100" height="840" alt="对比_03_08_15_静帧" src="https://github.com/user-attachments/assets/f909190d-48ff-417f-889f-63441dab1249" /># gps-gaussian-lab

> 稀疏视角下的实时人体三维重建实验。把少量视角的输入重建为可自由视角渲染的实时三维场景。
>
> **大学生创新训练计划 省级**（本人为主要负责人）

## 背景与问题

传统三维重建（如 NeRF、原始 3D Gaussian Splatting）通常需要几十到上百张视角图像，并且每个场景都要重新训练数小时。在真实应用中——比如抗震救灾、体育转播、文物3D重建——往往只有**几台相机**，而且需要**快速**输出。

前馈式（feed-forward）方法试图解决这个问题：用一个大模型学会“从稀疏视角直接推理出三维表示”，从而免去逐场景优化。

## 我做了什么

> **来源声明**：本项目基于清华大学与哈尔滨工业大学发表的 **GPS-Gaussian+** 工作：
> - 论文：[GPS-Gaussian+: Generalizable Pixel-Wise 3D Gaussian Splatting for Real-Time Human-Scene Rendering from Sparse Views](https://arxiv.org/pdf/2411.11363)
>
> 上游项目的原始 README 未纳入本仓库。但**本仓库保留了复现所需的目录结构**，其中以下目录/文件**源自上游项目**：
> `core/`、`lib/`、`gaussian_renderer/`、`config/`、`data_process/step_0rect.py`、`data_process/step_1.py`
>
> 下方说明**本人新增或修改的部分**。

本人的工作：

- 完成从环境搭建、数据准备到训练与推理的完整复现，跑通全流程，实现流程自动化
- `scripts/` — 诊断与调试脚本（重建质量排查、相机标定检查、时序稳定性分析等）
- `USAGE.md` — 四相机使用指南
- 定位并修复了导致「全幅模糊」的参数缩放问题：`run_interpolation.py` 需传入缩放后的 `Tf_x`，修复后端点 PSNR 由 10.9 dB 提升至 18.1–18.5 dB
- 稀疏多目适配，算法接入了工业相机，支持双目和四相机

## 流程图、技术栈

<img width="1600" height="1120" alt="系统总体结构与处理流程_预览" src="https://github.com/user-attachments/assets/3c45c49e-bb32-43a5-afa9-0b3ca9af9fee" />


`Python` `PyTorch` `CUDA` `COLMAP` `3D Gaussian Splatting` `diff-gaussian-rasterization`

## 结果

在自采的四相机数据（基线 60–75 cm）上完成端到端复现与调优：

| 配置 | 端点 PSNR |
|---|---|
| 修复前 | 10.9 dB（全幅模糊） |
| 修复 `Tf_x` 缩放问题 + `inverse_depth_init = 0.3` | **18.1 – 18.5 dB** |
| `inverse_depth_init = 0.35` | 17.9 dB |

修复后达到 18.0 dB 的水平；边缘能量指标由 17 提升至 213。



https://github.com/user-attachments/assets/8ca40d23-e05f-488e-aebd-edf497ac6d77



https://github.com/user-attachments/assets/2acb7a15-30be-43cb-9ef3-7c56357cb190


上面两个视频展示了项目初期到结项的优化成果，下图展示了项目关键节点生成视频的截取帧各项数据的对比
<img width="2100" height="840" alt="对比_03_08_15_静帧" src="https://github.com/user-attachments/assets/ab4e7e94-be55-4b12-b903-950b59ec5644" />


## 参考与致谢

- **GPS-Gaussian+** — Boyao Zhou, Shunyuan Zheng 等，清华大学 / 哈尔滨工业大学
  论文：https://arxiv.org/pdf/2411.11363
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) — INRIA GraphDeco
- [COLMAP](https://colmap.github.io/) — 运动恢复结构（SfM）
