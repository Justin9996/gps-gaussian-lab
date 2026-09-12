from __future__ import print_function, division

import argparse
import logging

import numpy as np
import cv2
import os
import random
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

from lib.human_loader import StereoHumanDataset, load_json_to_np, stereo_depth2flow
from lib.network import RtStereoHumanModel
from config.stereo_human_config import ConfigStereoHuman as config
from lib.train_recoder import Logger, file_backup
from lib.GaussianRender import pts2render
from lib.gs_utils.loss_utils import l1_loss, ssim
from lib.utils import stereo_rectify
from lib.gs_utils.image_utils import psnr
import lpips
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp
from lib.gs_utils.graphics_utils import getWorld2View2, getProjectionMatrix, focal2fov
from lib.human_loader import depth2pts, pts2depth_batch

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
import warnings
import trimesh 
warnings.filterwarnings("ignore", category=UserWarning)
from PIL import Image

import json 
import re

from copy import deepcopy


def read_calib(calib):  
    # print(calib)
    
    R = np.array(calib['R']).reshape((3, 3))
    T = np.array(calib['T']).reshape((3, 1))
    extr = np.zeros((3, 4))
    extr[:3, :3]  = R
    extr[:3, 3:] = T
    intr = np.zeros((3, 3))
    intr[:3, :3] = np.array(calib['K']).reshape((3, 3))
    H = 2048
    W = 1500
    if W>H:
        intr[0, 2] -= (W - H) / 2
        intr[:2] *= RS / H
    else:
        intr[1, 2] -= (H - W) / 2
        intr[:2] *= RS / W
    calib = intr @ extr
    return extr, intr, calib

def list_scene_ids(seq_root, tar_n):
    img_root = os.path.join(seq_root, 'img')
    scene_ids = set()
    if not os.path.exists(img_root):
        return []

    for sample_name in os.listdir(img_root):
        if not os.path.isdir(os.path.join(img_root, sample_name)):
            continue
        m = re.match(rf'^{re.escape(tar_n)}_s(\d+)_\d+$', sample_name)
        if not m:
            m = re.match(r'^s(\d+)_\d+$', sample_name)
        if m:
            scene_ids.add(int(m.group(1)))
    return sorted(scene_ids)


def get_scene_frames(seq_root, tar_n, s_id):
    img_root = os.path.join(seq_root, 'img')
    frames = []
    if not os.path.exists(img_root):
        return frames

    for sample_name in os.listdir(img_root):
        if not os.path.isdir(os.path.join(img_root, sample_name)):
            continue
        m = re.match(rf'^{re.escape(tar_n)}_s{s_id}_(\d+)$', sample_name)
        if not m:
            m = re.match(rf'^s{s_id}_(\d+)$', sample_name)
        if m:
            frame_id = int(m.group(1))
            img0 = os.path.join(seq_root, 'img', sample_name, '0.jpg')
            img1 = os.path.join(seq_root, 'img', sample_name, '1.jpg')
            prm = os.path.join(seq_root, 'parameter', sample_name, '0_1.json')
            if os.path.exists(img0) and os.path.exists(img1) and os.path.exists(prm):
                frames.append(frame_id)
    return sorted(frames)


def resolve_sample_name(seq_root, tar_n, s_id, frame_id):
    candidates = [
        f'{tar_n}_s{s_id}_{frame_id:04d}',
        f's{s_id}_{frame_id:04d}'
    ]
    for sample_name in candidates:
        if os.path.isdir(os.path.join(seq_root, 'img', sample_name)):
            return sample_name
    return None


def extr_interpolate_from_parameter(parm_name, loop_num, converge_deg=0.0):
    camera = load_json_to_np(parm_name)
    # 使用校正前原始外参(含真实相机旋转)做Slerp，校正后外参R≈I会丢失夹角信息
    extr0 = camera.get('orig_extr0', camera['extr0']).copy()
    extr1 = camera.get('orig_extr1', camera['extr1']).copy()
    # 校正后内参用于渲染(与校正后图像匹配)
    intr0 = camera['intr0']
    intr1 = camera['intr1']
    # 原始内参用于内参插值(与原始外参坐标系一致)
    orig_intr0 = camera.get('orig_intr0', intr0)
    orig_intr1 = camera.get('orig_intr1', intr1)

    # Apply toe-in convergence rotation (Y-axis) so Slerp produces an arc instead of film-sliding
    if converge_deg > 0:
        theta = np.deg2rad(converge_deg)
        c, s = np.cos(theta), np.sin(theta)
        R_left  = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)   # cam0: +θ around Y
        R_right = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)  # cam1: -θ around Y
        extr0[:3, :3] = R_left @ extr0[:3, :3]
        extr1[:3, :3] = R_right @ extr1[:3, :3]

    novel_extrs = []
    novel_intrs = []

    pose_0 = np.eye(4, dtype=np.float32)
    pose_1 = np.eye(4, dtype=np.float32)
    pose_0[:3] = extr0
    pose_1[:3] = extr1
    pose_0 = np.linalg.inv(pose_0)
    pose_1 = np.linalg.inv(pose_1)

    for ratio in np.linspace(0.0, 1.0, loop_num):
        rot_0 = pose_0[:3, :3]
        rot_1 = pose_1[:3, :3]
        rots = Rot.from_matrix(np.stack([rot_0, rot_1]))
        slerp = Slerp([0, 1], rots)
        rot = slerp(ratio)

        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = rot.as_matrix()
        pose[:3, 3] = ((1.0 - ratio) * pose_0 + ratio * pose_1)[:3, 3]
        pose = np.linalg.inv(pose)

        novel_extrs.append(pose[:3])
        novel_intrs.append((1.0 - ratio) * orig_intr0 + ratio * orig_intr1)

    return [novel_extrs], [novel_intrs]

class StereoHumanModel(nn.Module):
    def __init__(self, cfg, ckpt_path, novel_extrs, novel_intrs, seq_root, s_id=1, init_frame_id=0, render_res=1024):
        super().__init__()
        
        self.model = RtStereoHumanModel(cfg, with_gs_render=True)# RtStereoHumanModel(cfg, True)
        ckpt = torch.load(ckpt_path, map_location='cuda')
        self.model.load_state_dict(ckpt['network'], strict=True)
        self.model = self.model.cuda()
        self.model.eval()

        self.novel_extrs = novel_extrs
        self.novel_intrs = [[intr.copy() for intr in intrs] for intrs in novel_intrs]
        self.img_path = os.path.join(seq_root, 'img')
        self.msk_path = os.path.join(seq_root, 'mask')
        self.seq_root = seq_root

        sample_name = resolve_sample_name(seq_root, tar_n, s_id, init_frame_id)
        if sample_name is None:
            raise FileNotFoundError('Cannot find init frame %04d for scene s%d under %s' % (init_frame_id, s_id, seq_root))

        sample_img_path = os.path.join(self.img_path, sample_name, '%d.jpg' % from_list[0])
        sample_img = cv2.imread(sample_img_path)
        if sample_img is None:
            raise FileNotFoundError('Cannot read source image: %s' % sample_img_path)
        orig_h, orig_w = sample_img.shape[:2]

        # Proportional scale to render_res (max side), keep aspect ratio, divisible by 8 for RAFT
        max_side = max(orig_w, orig_h)
        scale = render_res / max_side
        self.width = (int(orig_w * scale) // 8) * 8
        self.height = (int(orig_h * scale) // 8) * 8
        self.scale = float(self.width) / orig_w
        print(f'Render: {orig_w}x{orig_h} → {self.width}x{self.height} (scale={self.scale:.3f})')

        depth_init0 = cfg.dataset.inverse_depth_init * np.ones((self.height, self.width))
        depth_init1 = cfg.dataset.inverse_depth_init * np.ones((self.height, self.width))

        parm_name = os.path.join(seq_root, 'parameter', sample_name, '%s_%s.json' % (str(cfg.dataset.source_id[0]), str(cfg.dataset.source_id[1])))

        camera = load_json_to_np(parm_name)
        self.s_id = s_id
        self.Tf_x = np.array([camera['Tf_x']]) * self.scale
        extr0 = camera['extr0']
        extr1 = camera['extr1']

        intr0 = camera['intr0'].copy()
        intr1 = camera['intr1'].copy()
        # Scale intrinsics for render resolution
        intr0[:2] *= self.scale
        intr1[:2] *= self.scale

        # Scale novel intrinsics too
        for intrs in self.novel_intrs:
            for intr in intrs:
                intr[:2] *= self.scale

        rect0 = intr0, depth_init0
        rect1 = intr1, depth_init1
        # 修复(2026-09): 画布与内参已 ×self.scale, flow_init 必须用缩放后的 Tf_x,
        # 否则 RS<3072 时初始视差比正确值大 1/scale 倍(官方 scale=1 不触发此 bug)
        flow0, flow1 = stereo_depth2flow(rect0, rect1, self.Tf_x[0])

        self.lpts_init = torch.FloatTensor(flow0).cuda()
        self.rpts_init = torch.FloatTensor(flow1).cuda()
        
        self.intrinsics = [torch.FloatTensor(intr0), torch.FloatTensor(intr1)] 
        self.extrinsics = [torch.FloatTensor(extr0), torch.FloatTensor(extr1)] 
        
    def tensor2np(self, img_tensor):
        img_np = img_tensor.permute(0, 2, 3, 1)[0].detach().cpu().numpy()
        img_np = img_np * 255
        img_np = img_np[:, :, ::-1].astype(np.uint8)
        return img_np

    def get_item_free(self, frame_id, view_id):
        sample_name = resolve_sample_name(self.seq_root, tar_n, self.s_id, frame_id)
        if sample_name is None:
            raise FileNotFoundError('Missing sample for scene s%d frame %04d' % (self.s_id, frame_id))

        img0 = np.array(Image.open(self.img_path+'/%s/%d.jpg'%(sample_name, from_list[0]))).astype(np.float32)
        img1 = np.array(Image.open(self.img_path+'/%s/%d.jpg'%(sample_name, to_list[0]))).astype(np.float32)
        msk0 = np.array(Image.open(self.msk_path+'/%s/%d.jpg'%(sample_name, from_list[0]))).astype(np.float32)
        msk1 = np.array(Image.open(self.msk_path+'/%s/%d.jpg'%(sample_name, to_list[0]))).astype(np.float32)

        # Resize to render resolution (keep aspect ratio)
        if hasattr(self, 'scale') and self.scale < 0.999:
            new_w, new_h = self.width, self.height
            img0 = cv2.resize(img0, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            img1 = cv2.resize(img1, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            msk0 = cv2.resize(msk0, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            msk1 = cv2.resize(msk1, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        
        img0 = torch.from_numpy(img0).permute(2, 0, 1).unsqueeze(0).cuda()
        img1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).cuda()
        msk0 = torch.from_numpy(msk0).permute(2, 0, 1).unsqueeze(0).cuda()
        msk1 = torch.from_numpy(msk1).permute(2, 0, 1).unsqueeze(0).cuda()
        

        img0 = 2 * (img0 / 255.0) - 1.0
        img1 = 2 * (img1 / 255.0) - 1.0

        msk0 /= 255
        msk1 /= 255 



        intr0_ = self.intrinsics[0].unsqueeze(0).cuda()
        intr1_ = self.intrinsics[1].unsqueeze(0).cuda()
        extr0 = self.extrinsics[0].unsqueeze(0).cuda()
        extr1 = self.extrinsics[1].unsqueeze(0).cuda()
        Tf_x = torch.FloatTensor([self.Tf_x[0]]).float().cuda().clone()

        flow0, flow1 = self.lpts_init, self.rpts_init

        intr0 = intr0_.clone()
        intr1 = intr1_.clone()

        l_view = {
            'img': img0,
            'mask': msk0,
            'intr': intr0,
            'ref_intr': intr1,
            'extr': extr0,
            'Tf_x': Tf_x, 
            'flow_init': flow0.unsqueeze(0).unsqueeze(0)  
        }

        r_view = {
            'img': img1,
            'mask': msk1,
            'intr': intr1,
            'ref_intr': intr0,
            'extr': extr1,
            'Tf_x': -Tf_x, 
            'flow_init': flow1.unsqueeze(0).unsqueeze(0)  
        }

        novel_intr = self.novel_intrs[0][view_id]#[frame_id] # from-dependent not frame-dependent

        novel_extr = self.novel_extrs[0][view_id]


        width, height = self.width, self.height
        R = np.array(novel_extr[:3, :3], np.float32).reshape(3, 3).transpose(1, 0)
        T = np.array(novel_extr[:3, 3], np.float32)

        FovX = focal2fov(novel_intr[0, 0], width)
        FovY = focal2fov(novel_intr[1, 1], height)
        projection_matrix = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=FovX, fovY=FovY,
                                                K=novel_intr, h=height, w=width).transpose(0, 1)
        world_view_transform = torch.tensor(getWorld2View2(R, T, np.array([0.0, 0.0, 0.0]), 1.0)).transpose(0, 1)
        full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
        camera_center = world_view_transform.inverse()[3, :3]

        novel_view = {
            'height': [height],
            'width': [width],
            'FovX': [torch.FloatTensor(np.array(FovX)).cuda()],
            'FovY': [torch.FloatTensor(np.array(FovY)).cuda()],
            'world_view_transform':[world_view_transform.cuda()],
            'full_proj_transform': [full_proj_transform.cuda()],
            'camera_center': [camera_center.cuda()]
        }

        dict_tensor = {
            'lmain': l_view,
            'rmain': r_view,
            'novel_view': novel_view
        }

        return dict_tensor

if __name__ == '__main__':
    # python run_interpolation.py -i example_data
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, required=True, help='input sequence') # 'zymlqj'
    parser.add_argument('--loop-num', type=int, default=20, help='interpolation frames between two source views')
    parser.add_argument('--max-frames', type=int, default=60, help='maximum number of output frames')
    parser.add_argument('--start-frame', type=int, default=0, help='first frame index to render from')
    parser.add_argument('--crop', type=int, default=20, help='crop pixels from each side (default 20, set 0 for no crop)')
    parser.add_argument('--smooth', type=str, default='pingpong', choices=['pingpong', 'forward', 'backward', 'loop'],
                        help='camera path mode: pingpong=来回, forward=单向, backward=反向, loop=循环')
    parser.add_argument('--res', type=int, default=1024, help='render resolution (max side), default 1024')
    parser.add_argument('--converge', type=float, default=0.0, help='toe-in convergence angle in degrees (e.g. 7 for 2m subject at 0.5m baseline)')
    arg = parser.parse_args()
    
    tar_n = arg.input
    
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')

    cfg = config()
    cfg.load("config/stage.yaml")
    cfg = cfg.get_cfg()

    cfg.defrost()
    dt = datetime.today()
    cfg.exp_name = 'gps_plus' # TODO

    cfg.record.show_path = "experiments/%s/show_free_%s" % (cfg.exp_name, tar_n)
    cfg.restore_ckpt = 'gps_plus_final.pth' # TODO
    cfg.freeze()
    LOOP_NUM = arg.loop_num

    seq_root = os.path.join(cfg.dataset.local_data_root, 'test', tar_n + '_process')
    if not os.path.exists(seq_root):
        raise FileNotFoundError('Missing test sequence: %s' % seq_root)

    Path(cfg.record.show_path).mkdir(exist_ok=True, parents=True)


    from_list = [0]
    to_list = [1]
    RS = arg.res
    data_root = cfg.dataset.val_data_root
    scene_ids = list_scene_ids(seq_root, tar_n)
    if len(scene_ids) == 0:
        raise RuntimeError('No scene folders found under %s' % os.path.join(seq_root, 'img'))

    renders = []
    scene_frame_ids = []
    for s_id in scene_ids:
        scene_frames = get_scene_frames(seq_root, tar_n, s_id)
        if len(scene_frames) == 0:
            raise RuntimeError('Scene s%d has zero valid frames after filtering.' % s_id)

        sample0 = resolve_sample_name(seq_root, tar_n, s_id, scene_frames[0])
        if sample0 is None:
            raise RuntimeError('Scene s%d has no resolvable sample for frame %04d' % (s_id, scene_frames[0]))
        parm_name = os.path.join(seq_root, 'parameter', sample0, '%s_%s.json' % (str(cfg.dataset.source_id[0]), str(cfg.dataset.source_id[1])))
        novel_extrs, novel_intrs = extr_interpolate_from_parameter(parm_name, LOOP_NUM, converge_deg=arg.converge)
        renders.append(StereoHumanModel(cfg, cfg.restore_ckpt, [novel_extrs[0]], novel_intrs, seq_root, s_id, init_frame_id=scene_frames[0], render_res=arg.res))
        scene_frame_ids.append(scene_frames)

    if min(len(v) for v in scene_frame_ids) == 0:
        raise RuntimeError('At least one scene has zero frames in test sequence.')
    
    cut = arg.crop
    smooth_mode = arg.smooth
    start_frame = max(0, arg.start_frame)
    end_frame = min(start_frame + arg.max_frames, min(len(v) for v in scene_frame_ids))

    # Build camera path based on smooth_mode
    if len(renders) == 1:
        # Single scene: create pingpong or loop behavior
        if smooth_mode == 'pingpong':
            # Go forward then backward
            scene_path = [(0, False), (0, True)]
        elif smooth_mode == 'loop':
            # Go forward only, wrap around
            scene_path = [(0, False)]
        elif smooth_mode == 'backward':
            scene_path = [(0, True)]
        else:  # forward
            scene_path = [(0, False)]
    else:
        if smooth_mode == 'pingpong':
            scene_path = [(i, False) for i in range(len(renders))] + [(i, True) for i in range(len(renders) - 1, -1, -1)]
        elif smooth_mode == 'loop':
            scene_path = [(i, False) for i in range(len(renders))]
        else:
            scene_path = [(i, False) for i in range(len(renders))]

    for fr_i in tqdm(range(start_frame, end_frame)):
        if smooth_mode == 'loop':
            wi_ct = fr_i // LOOP_NUM
            scene_id, reverse_flag = scene_path[wi_ct % len(scene_path)]
            view_id = fr_i % LOOP_NUM
        else:
            wi_ct = fr_i // LOOP_NUM
            scene_id, reverse_flag = scene_path[wi_ct % len(scene_path)]
            view_id = (LOOP_NUM - 1) - (fr_i % LOOP_NUM) if reverse_flag else (fr_i % LOOP_NUM)
        with torch.no_grad():
            real_frame_id = scene_frame_ids[scene_id][fr_i]
            data = renders[scene_id].get_item_free(real_frame_id, view_id)
            out = renders[scene_id].model(data)
            # 按插值比例加权：ratio=0 纯左相机, ratio=1 纯右相机
            interp_ratio = view_id / max(LOOP_NUM - 1, 1)
            data['interp_ratio'] = interp_ratio
            data = pts2render(data, bg_color=cfg.dataset.bg_color) 
            tmp_novel = data['novel_view']['img_pred'][0].detach()
            tmp_novel *= 255
            tmp_novel = tmp_novel.permute(1, 2, 0).cpu().numpy()
            # 裁剪按实际渲染画布(H,W)而不是 RS: RS 只约束最长边, 非方画布时
            # 旧写法 tmp_novel[cut:RS-cut] 会截短另一轴(曾导致输出 472x316 而非 512x...)
            h_canvas, w_canvas = tmp_novel.shape[:2]
            y0, y1 = cut, max(cut, h_canvas - cut)
            x0, x1 = cut, max(cut, w_canvas - cut)
            tmp_img_name = '%s/%03d.jpg' % (cfg.record.show_path, fr_i)
            cv2.imwrite(tmp_img_name, tmp_novel[y0:y1, x0:x1, ::-1].astype(np.uint8))
