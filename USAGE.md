# GPS-Gaussian+ 四相机完整使用指南

> **论文**: GPS-Gaussian+: Generalizable Pixel-Wise 3D Gaussian Splatting (T-PAMI 2025)
> **相机**: 4 台，水平直线排列在人物正前方，toe-in 指向人物

---

## 目录

- [核心概念](#核心概念)
- [相机摆放](#相机摆放)
- [完整流程](#完整流程)
- [Step 0: COLMAP 标定](#step-0-colmap-标定)
- [Step 1: 四相机采集](#step-1-四相机采集)
- [Step 2: 立体校正](#step-2-立体校正)
- [Step 3: 新视角数据](#step-3-新视角数据)
- [Step 4: 自由视角渲染](#step-4-自由视角渲染)
- [Step 5: 合成视频](#step-5-合成视频)
- [参数速查](#参数速查)
- [问题排查](#问题排查)

---

## 核心概念

```
4 台相机 → 1 个工作集 → 校正(cam_0, cam_3) → 深度估计 → 3DGS 渲染 → 自由视角
```

原论文设计：多台相机 → 滑动窗口工作集（每 n 台一组）。最左最右做校正源视图，中间相机做新视角监督。

---

## 相机摆放

```
                    人物 🧍
                     |
                     |  2m
                     |
    cam_0  cam_1  cam_2  cam_3
      ●──────●──────●──────●
      ←───── 60~75cm ─────→
```

| 参数 | 值 | 说明 |
|------|-----|------|
| 排列 | 水平直线 | 人物正前方 |
| 朝向 | **toe-in 指向人物** | 不能平行朝前 |
| 相邻间距 | 20~25cm | |
| cam_0↔cam_3 | 60~75cm | |
| 距离 | 2m | 人物到相机连线 |
| 高度 | 四台一致 | ~1.2~1.5m |

**验证**：摆好后检查每台预览——人物必须在画面中央±1/3范围内，不能跑出画面。

---

## 环境

| 环境 | 作用 |
|------|------|
| Windows Python | 海康相机采集 |
| WSL `gps_plus` conda | COLMAP + 校正 + 渲染 |
| WSL `apt install colmap` | COLMAP 标定 |
| WSL `apt install ffmpeg` | 合成视频 |

---

## 完整流程

```
Step 0: COLMAP 标定     → sparse/0/cameras.bin + images.bin
Step 1: 四相机采集       → dataset/frame*_cam{0..3}.jpg
Step 2: 立体校正         → processed_data/.../0.jpg, 1.jpg + 相机参数
Step 3: 新视角数据       → processed_data/.../2.jpg ~ 5.jpg
Step 4: 自由视角渲染     → 渲染帧
Step 5: 合成视频         → output.mp4
```

---

## Step 0: COLMAP 标定

> ⚠️ 相机摆好后不能动。标定后直接采集。

### 0.1 拍标定帧

相机摆好，场景布置好纹理（杂物、海报、彩色物品），拍第一帧：

```
gaussian-splatting/dataset/
├── frame0_cam0.jpg
├── frame0_cam1.jpg
├── frame0_cam2.jpg
├── frame0_cam3.jpg
```

### 0.2 跑 COLMAP

```bash
# WSL
cd /mnt/d/26dachuang/code/GPS_plus-main

colmap automatic_reconstructor \
  --workspace_path ./colmap_ws \
  --image_path ./gaussian-splatting/dataset \
  --camera_model PINHOLE \
  --single_camera 1
```

### 0.3 检查结果

```bash
conda run -n gps_plus python -c "
import sys; sys.path.insert(0,'data_process')
from colmap_read_model import read_cameras_binary
cam = list(read_cameras_binary('colmap_ws/sparse/0/cameras.bin').values())[0]
p = cam.params
print(f'{cam.width}x{cam.height}  fx={p[0]:.1f} fy={p[1]:.1f}')
# fx 应该在 0.5~1.5×图像宽度之间
"
```

### 0.4 部署

```bash
mkdir -p gaussian-splatting/dataset/sparse/0
cp colmap_ws/sparse/0/cameras.bin gaussian-splatting/dataset/sparse/0/
cp colmap_ws/sparse/0/images.bin gaussian-splatting/dataset/sparse/0/
```

---

## Step 1: 四相机采集

> Windows PowerShell

```powershell
python "D:\26dachuang\code\GPS_plus-main\capture_auto.py" --num-frames 60 --exposure 10000
```

| 参数 | 默认 | 说明 |
|------|------|------|
| `--num-frames` | 60 | 采集帧数 |
| `--exposure` | 10000 | 曝光 μs |
| `--save-dir` | `...gaussian-splatting/dataset` | 不要改 |

输出：`frame0_cam0.jpg` ~ `frame59_cam3.jpg`，240 张。

## Step 2: 立体校正

> WSL

```bash
cd /mnt/d/26dachuang/code/GPS_plus-main
conda run -n gps_plus python data_process/step_0rect_custom.py -t test -n 4
```

控制台输出基线距离和 `inverse_depth_init` 推荐值，**记下来**。

## Step 3: 新视角数据

```bash
conda run -n gps_plus python data_process/step_1_custom.py -t test -n 4
```

输出结构：
```
img/s1_0000/
├── 0.jpg  ← cam_0 校正 (Step 2)
├── 1.jpg  ← cam_3 校正 (Step 2)
├── 2.jpg  ← cam_1 原始 (Step 3)
├── 3.jpg  ← cam_2 原始 (Step 3)
├── 4.jpg  ← cam_0 原始 (Step 3)
└── 5.jpg  ← cam_3 原始 (Step 3)
```

## Step 4: 自由视角渲染

### 4.1 更新配置

```bash
nano config/stage.yaml
```

```yaml
dataset:
  inverse_depth_init: 0.3   # 2026-09 定值, 见「参数速查」；先确保 flow_init 修复已生效
```

### 4.2 渲染

```bash
conda run -n gps_plus python run_interpolation.py \
  -i custom_data --loop-num 30 --max-frames 90 --res 1024 --crop 0 --smooth pingpong
```

| 参数 | 8GB 显存 | 12GB+ 显存 |
|------|----------|------------|
| `--res` | 512 | 1024 |
| `--loop-num` | 20~30 | 30~60 |

> ⚠️ 实测（2026-09，办公室数据集）：输出分辨率对观感影响远小于 `inverse_depth_init`。
> - 一律用 `--crop 0`。旧代码 `--crop 20` 会把非方形画布的短边截成
>   `(短边-20)` 并残留 20px 偏移 → 输出 472×316 而非 512×N，此 bug 已修复
>   （run_interpolation.py 保存时按实际画布裁剪）。
> - `--res` 建议直接 1024（RTX4060 8GB 实测可跑 1024×680，1.3s/帧）。

## Step 5: 合成视频

```bash
conda run -n gps_plus python scripts/make_video.py \
  -i experiments/gps_plus/show_free_custom_data \
  -o output.mp4 --fps 24
```

或 ffmpeg：
```bash
conda deactivate
ffmpeg -y -framerate 10 -i experiments/gps_plus/show_free_custom_data/%03d.jpg \
  -c:v libx264 -pix_fmt yuv420p -crf 18 output.mp4
```

## 参数速查

### inverse_depth_init

⚠️ 两个坑叠加造成"全糊"（2026-09 已全部修复/定值）：

1. **flow_init 尺度 bug（第一主因，已修）**：`run_interpolation.py` 原来把**全分辨率**
   `Tf_x` 传给 `stereo_depth2flow`，而画布与内参已 ×scale（`--res 512/1024` 时画布缩小 6×/3×），
   初始视差比正确值大 `1/scale` 倍（RS512≈−353px vs 正确 +40~+100px），远超 RAFT 搜索范围
   → 深度全错 → 模糊+重影+形变。官方数据画布恰为 1024 且 scale=1，从不触发，所以官方代码没事。
   修复：传 `self.Tf_x[0]`（已缩放）。**注意：早期实验里"0.1 比 0.3 好"正是该 bug 的隐式补偿
   （scale=1/3 时 0.1×3=0.3），修复后必须用 0.3 附近的值。**
2. **inverse_depth_init 数值**：官方默认 0.3（≈1÷最大景深 3.3m 的粗估）；本仓库旧值 0.67
   （注释"1/2m 拍摄距离"）理解错误——它不是"1÷拍摄距离"，而是"1÷(该次坐标单位下最大景深)"。

| 拍摄距离 | 建议初值 |
|---------|--------|
| 1.5m | 先试 0.4，再试 0.3 |
| 2.0m | 先试 0.35，再试 0.3 |
| 2.5~3.0m | 先试 0.3，再试 0.25 |
| 大办公室/深场景(5m+) | 0.25~0.3 |

**实测证据**（办公室 4 相机数据，2026-09，修复 flow bug 后）：
- `0.67`：整段全糊，端点 PSNR 10.9 dB（修复前）
- 修复 + `0.3`：端点 PSNR **18.1~18.5 dB**（≈官方 example 的 18.0 dB），边缘能量 17→213
- `0.35`：17.9 dB（0.3 略优，且 0.3 是官方训练默认，通用性最好）

**调参方法**：改 `config/stage.yaml` 后跑单帧
`run_interpolation.py -i custom_data --loop-num 20 --max-frames 1 --res 1024 --crop 0 --smooth forward`，
试 0.25 / 0.3 / 0.35，比较人物轮廓锐度后定值。

### 渲染

| 显存 | --res |
|------|-------|
| 6GB | 384 |
| 8GB | 1024（实测可跑，1.3s/帧） |
| 12GB | 1280~1536 |

## 问题排查

| 问题 | 解决 |
|------|------|
| COLMAP 失败 | 场景纹理不够 + 加海报/杂物 |
| fx 异常 | 标定崩了，重跑 COLMAP |
| `sparse/0 not found` | COLMAP 没跑或路径不对 |
| CUDA OOM | 降低 `--res` |
| 渲染全黑 | 增大 `inverse_depth_init` |
| **全幅模糊/雾感/重影** | **先确认 flow_init 修复生效（run_interpolation.py 传缩放后 Tf_x，2026-09 已修）；再把 `inverse_depth_init` 调到 0.3 附近；左右曝光差异大时先手工统一曝光/白平衡** |
| **输出尺寸异常(472×316 等)** | 用 `--crop 0`（裁切 bug 已修） |
| **人物变形/视角抖动** | 相机加 toe-in 会聚并保证 COLMAP 标定质量（外参误差会让对应端点视角出现系统性偏移，实测右相机 -25px） |
| 人体变形 | 调整 `inverse_depth_init` ±0.1 |

### 拍摄侧检查单（对照官方训练分布：10 机直线阵 1.6m、工作集 4、源对 ~0.5m/张角 ~12°、物距 ~2m、1K 图）

1. **用 -n 4 工作集**：标定 4 台后，`step_0rect_custom.py -t test -n 4` 用最左最右（60~75cm 基线、~12-17°），不要切成 -n 2 相邻对（20cm/6° 只有官方一半张角，深度弱、环绕感差）。USAGE 中的四相机摆放本身正确。
2. **多机硬同步**：`capture_auto.py` 目前 TriggerMode=OFF + 顺序取帧 = 无同步，动体帧间各相机时刻不一致会直接造成重影/形变；动作用外触发或只拍慢动作。
3. **固定曝光与白平衡**：实测 s1 左右亮度比 0.83、s3 1.21（±17~21% 曝光差），作者 issue 也建议先做左右颜色/光照校正；拍摄时改手动曝光 + 手动白平衡，避免 AE/AWB 逐帧漂移。
4. **人物为主体**：官方构图人物占画面 60%+、景深跨度 ~1.5-2.3m；避免 3K 广角里人物小 + 深背景（5-7m）的大跨度场景，会让深度估计与重影变差。
5. **标定质量**：COLMAP 跑完后抽查左右端点视角重建误差（本文档 step_0 输出 0/1 行对齐 + 单帧渲染端点与原始照片对比，若出现固定垂直偏移说明该相机外参差，重跑 COLMAP 或加标定帧）。
