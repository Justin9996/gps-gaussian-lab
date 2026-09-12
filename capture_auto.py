#!/usr/bin/env python3
"""
海康四相机自动采集脚本
用法: python capture_auto.py --num-frames 60
使用 MVS SDK 官方 Python 封装 (MvImport)
"""

import sys
import os

# 添加 SDK Python 路径
_MVS_PYTHON = r"D:\26dachuang\code\GPS_plus-main\software\MVS\Development\Samples\Python"
sys.path.insert(0, os.path.join(_MVS_PYTHON, "MvImport"))

from ctypes import *
from MvCameraControl_class import *
from CameraParams_header import *
from CameraParams_const import *

import argparse
from pathlib import Path
import cv2
import numpy as np


def decode(arr):
    bs = bytes(arr)
    z = bs.find(0)
    if z >= 0:
        bs = bs[:z]
    for enc in ("gbk", "utf-8", "latin-1"):
        try:
            return bs.decode(enc)
        except:
            pass
    return str(bs)


def frame_to_bgr(cam, frame):
    info = frame.stFrameInfo
    w, h = info.nWidth, info.nHeight
    dst = np.zeros(h * w * 3, dtype=np.uint8)

    stCvt = MV_CC_PIXEL_CONVERT_PARAM_EX()
    stCvt.nWidth = w
    stCvt.nHeight = h
    stCvt.enSrcPixelType = info.enPixelType
    stCvt.pSrcData = frame.pBufAddr
    stCvt.nSrcDataLen = info.nFrameLen
    stCvt.enDstPixelType = PixelType_Gvsp_BGR8_Packed
    stCvt.pDstBuffer = dst.ctypes.data_as(POINTER(c_ubyte))
    stCvt.nDstBufferSize = len(dst)

    ret = cam.MV_CC_ConvertPixelTypeEx(stCvt)
    if ret == MV_OK:
        return dst.reshape(h, w, 3).copy()

    if info.enPixelType == PixelType_Gvsp_Mono8:
        gray = np.ctypeslib.as_array(frame.pBufAddr, shape=(h, w))
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    print(f"  [WARN] Convert: type=0x{info.enPixelType:08X} ret=0x{ret:08X}")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-frames", type=int, default=60)
    parser.add_argument("--save-dir", type=str,
                        default="D:/26dachuang/code/GPS_plus-main/gaussian-splatting/dataset")
    parser.add_argument("--exposure", type=float, default=10000)
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Hikvision 4-Camera Auto-Capture  (using MvImport)")
    print(f"  Frames: {args.num_frames}  |  Exposure: {args.exposure} us")
    print(f"  Save to: {save_dir}")
    print("=" * 60)

    NUM_CAMS = 4  # 四相机

    # 1. Init
    print("\n[1/6] Init SDK...")
    ret = MvCamera.MV_CC_Initialize()
    if ret != MV_OK:
        print(f"  [FAIL] Init: 0x{ret:08X}")
        return

    cams = []
    try:
        # 2. Enum
        print("[2/6] Enum devices...")
        devList = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, devList)
        if ret != MV_OK:
            print(f"  [FAIL] Enum: 0x{ret:08X}")
            return
        n = devList.nDeviceNum
        print(f"  Found {n} device(s)")
        if n < NUM_CAMS:
            print(f"  [ERROR] Need {NUM_CAMS} cameras! Found {n}. Connect all?")
            return

        for i in range(min(n, 4)):
            dev = cast(devList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            t = dev.nTLayerType
            if t == MV_GIGE_DEVICE:
                g = dev.SpecialInfo.stGigEInfo
                ip = g.nCurrentIp
                print(f"  [{i}] GigE  {decode(g.chModelName)}  "
                      f"IP={ip & 0xFF}.{(ip >> 8) & 0xFF}.{(ip >> 16) & 0xFF}.{(ip >> 24) & 0xFF}")
            elif t == MV_USB_DEVICE:
                u = dev.SpecialInfo.stUsb3VInfo
                print(f"  [{i}] USB   {decode(u.chModelName)}")

        # 3. Open all cameras
        print("[3/6] Open devices...")
        for idx in range(NUM_CAMS):
            cam = MvCamera()
            stDevInfo = cast(devList.pDeviceInfo[idx], POINTER(MV_CC_DEVICE_INFO)).contents
            ret = cam.MV_CC_CreateHandle(stDevInfo)
            if ret != MV_OK:
                print(f"  [FAIL] CreateHandle cam{idx}: 0x{ret:08X}")
                return
            ret = cam.MV_CC_OpenDevice()
            if ret != MV_OK:
                print(f"  [FAIL] OpenDevice cam{idx}: 0x{ret:08X}")
                return

            # Config
            cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
            cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BayerRG8)
            cam.MV_CC_SetFloatValue("ExposureTime", args.exposure)
            cam.MV_CC_SetEnumValue("ExposureAuto", MV_EXPOSURE_AUTO_MODE_CONTINUOUS)
            cam.MV_CC_SetEnumValue("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS)
            cams.append(cam)
            print(f"  Cam{idx} OK  ({decode(stDevInfo.SpecialInfo.stGigEInfo.chModelName)})")

        # 4. Start
        print("[4/6] Start grabbing...")
        for i, cam in enumerate(cams):
            ret = cam.MV_CC_StartGrabbing()
            if ret != MV_OK:
                print(f"  [FAIL] StartGrabbing cam{i}: 0x{ret:08X}")
                return

        # 5. Capture
        print(f"[5/6] Capturing {args.num_frames} frames ({NUM_CAMS} cams)...")

        # Discard first few for AE
        for _ in range(5):
            for cam in cams:
                stFrame = MV_FRAME_OUT()
                cam.MV_CC_GetImageBuffer(stFrame, 500)
                cam.MV_CC_FreeImageBuffer(stFrame)

        saved = 0
        pid = 0
        while saved < args.num_frames:
            frames = []
            ok = True
            for cam in cams:
                stFrame = MV_FRAME_OUT()
                ret = cam.MV_CC_GetImageBuffer(stFrame, 2000)
                if ret == MV_OK:
                    frames.append(stFrame)
                else:
                    ok = False
                    break

            if ok and len(frames) == NUM_CAMS:
                imgs = []
                for i, cam in enumerate(cams):
                    bgr = frame_to_bgr(cam, frames[i])
                    if bgr is None:
                        imgs = []
                        break
                    imgs.append(bgr)

                if len(imgs) == NUM_CAMS:
                    for i, bgr in enumerate(imgs):
                        cv2.imwrite(str(save_dir / f"frame{pid}_cam{i}.jpg"), bgr)
                    if saved % 10 == 0:
                        print(f"  [{saved:4d}/{args.num_frames}]")
                    saved += 1
                    pid += 1

            for i, cam in enumerate(cams):
                if i < len(frames):
                    cam.MV_CC_FreeImageBuffer(frames[i])

        print(f"  Done! {saved} frames.")

        # 6. Stop
        print("[6/6] Cleanup...")
        for cam in cams:
            cam.MV_CC_StopGrabbing()
            cam.MV_CC_CloseDevice()
            cam.MV_CC_DestroyHandle()

    finally:
        MvCamera.MV_CC_Finalize()

    for i in range(NUM_CAMS):
        c = len(list(save_dir.glob(f"frame*_cam{i}.jpg")))
        print(f"  cam{i}: {c} images")
    print("  All done!")


if __name__ == "__main__":
    main()
