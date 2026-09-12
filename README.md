# gps-gaussian-lab

> 稀疏视角下的实时人体三维重建实验。把少量视角的输入重建为可自由视角渲染的实时三维场景。
>
> **大学生创新训练计划 省级立项**（本人为主要负责人）

## 背景与问题

传统三维重建（如 NeRF、原始 3D Gaussian Splatting）通常需要几十到上百张视角图像，并且每个场景都要重新训练数小时。在真实应用中——比如远程会议、体育转播、虚拟直播——你往往只有**几台相机**，而且需要**实时**输出。

前馈式（feed-forward）方法试图解决这个问题：用一个大模型学会“从稀疏视角直接推理出三维表示”，从而免去逐场景优化。

## 我做了什么

> **来源声明**：本项目基于清华大学与哈尔滨工业大学发表的 **GPS-Gaussian+** 工作：
> - 论文：[GPS-Gaussian+: Generalizable Pixel-Wise 3D Gaussian Splatting for Real-Time Human-Scene Rendering from Sparse Views](https://arxiv.org/pdf/2411.11363)
>
> 上游代码与其原始 README 未纳入本仓库。本仓库仅包含**本人在此基础上进行的工作**。

本人的工作：

- 完成从环境搭建、数据准备到训练与推理的完整复现，跑通全流程
- 构建数据预处理管线（视角矫正、新视角处理），适配自采数据
- 编写 40+ 个诊断与调试脚本，用于定位重建质量、相机标定、深度一致性问题
- （在此补充：你在原方法基础上做了哪些具体改动、对比了什么、得到了什么结论）

## 技术栈

`Python` `PyTorch` `CUDA` `COLMAP` `3D Gaussian Splatting` `diff-gaussian-rasterization`

## 结果

（在此补充量化结果：重建质量指标、渲染帧率、与基线的对比、你的改进带来了什么变化）

## 如何运行

```bash
conda env create --file environment.yml
conda activate gps_plus
# 数据准备与预处理
python data_process/step_0rect.py
python data_process/step_1.py
# 训练
python train.py
```

## 参考与致谢

- **GPS-Gaussian+** — Boyao Zhou, Shunyuan Zheng 等，清华大学 / 哈尔滨工业大学
  论文：https://arxiv.org/pdf/2411.11363
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) — INRIA GraphDeco
- [COLMAP](https://colmap.github.io/) — 运动恢复结构（SfM）
