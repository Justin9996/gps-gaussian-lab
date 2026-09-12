"""相机诊断：枚举所有海康设备"""
import ctypes

dll_path = r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64\MvCameraControl.dll"
dll = ctypes.windll.LoadLibrary(dll_path)
dll.MV_CC_Initialize.restype = ctypes.c_int

# ---- 结构体定义 ----
class MV_GIGE_DEV_INFO(ctypes.Structure):
    _fields_ = [
        ("nNetExport", ctypes.c_uint32), ("nCurrentIp", ctypes.c_uint32),
        ("nCurrentSubNetMask", ctypes.c_uint32), ("nDefultGateWay", ctypes.c_uint32),
        ("chManufacturerName", ctypes.c_char * 32), ("chModelName", ctypes.c_char * 32),
        ("chDeviceVersion", ctypes.c_char * 32), ("chManufacturerSpecificInfo", ctypes.c_char * 48),
        ("chSerialNumber", ctypes.c_char * 16), ("chUserDefinedName", ctypes.c_char * 16),
        ("nNetExport2", ctypes.c_uint32), ("nReserved", ctypes.c_uint32 * 4),
    ]

class MV_USB_DEV_INFO(ctypes.Structure):
    _fields_ = [
        ("chDeviceGUID", ctypes.c_char * 38), ("chUserDefinedName", ctypes.c_char * 64),
        ("chManufacturerName", ctypes.c_char * 64), ("chModelName", ctypes.c_char * 64),
        ("chFamilyName", ctypes.c_char * 64), ("chDeviceVersion", ctypes.c_char * 64),
        ("chManufacturerSpecificInfo", ctypes.c_char * 64), ("chSerialNumber", ctypes.c_char * 64),
        ("nCcdType", ctypes.c_uint32), ("nDeviceIpAddressCfg", ctypes.c_uint32),
        ("nDeviceIpAddressCurrent", ctypes.c_uint32), ("nReserved", ctypes.c_uint32 * 4),
    ]

class MV_DEV_INFO_UNION(ctypes.Union):
    _fields_ = [("stGigE", MV_GIGE_DEV_INFO), ("stUSB", MV_USB_DEV_INFO)]

class MV_CC_DEVICE_INFO(ctypes.Structure):
    _anonymous_ = ("info",)
    _fields_ = [
        ("nMajorVer", ctypes.c_uint16), ("nMinorVer", ctypes.c_uint16),
        ("nMacAddrHigh", ctypes.c_uint32), ("nMacAddrLow", ctypes.c_uint32),
        ("nTLayerType", ctypes.c_uint32), ("nReserved", ctypes.c_uint32 * 4),
        ("info", MV_DEV_INFO_UNION),
    ]

class MV_CC_DEVICE_INFO_LIST(ctypes.Structure):
    _fields_ = [("nDeviceNum", ctypes.c_uint32), ("pDeviceInfo", ctypes.POINTER(MV_CC_DEVICE_INFO) * 256)]


def decode(arr):
    bs = memoryview(arr).tobytes()
    n = bs.find(b'\x00')
    if n >= 0:
        bs = bs[:n]
    for enc in ['gbk', 'utf-8', 'latin-1']:
        try:
            return bs.decode(enc)
        except:
            pass
    return str(bs)


dll.MV_CC_Initialize()
dev_list = MV_CC_DEVICE_INFO_LIST()
ret = dll.MV_CC_EnumDevices(0x01 | 0x04, ctypes.byref(dev_list))
print(f"EnumDevices ret=0x{ret:08X}, count={dev_list.nDeviceNum}")

for i in range(dev_list.nDeviceNum):
    dev = dev_list.pDeviceInfo[i].contents
    t = dev.nTLayerType
    mac_h = dev.nMacAddrHigh
    mac_l = dev.nMacAddrLow
    mac = ":".join(f"{b:02X}" for b in mac_h.to_bytes(4, "big")[-2:] + mac_l.to_bytes(4, "big"))
    type_str = "GigE" if t == 1 else ("USB3" if t == 4 else f"OTHER(0x{t:08X})")
    print(f"\n--- Device {i} ---")
    print(f"  Type: {type_str}")
    print(f"  MAC: {mac}")

    if t == 1:
        g = dev.info.stGigE
        ip = g.nCurrentIp
        print(f"  IP: {ip & 0xFF}.{(ip >> 8) & 0xFF}.{(ip >> 16) & 0xFF}.{(ip >> 24) & 0xFF}")
        print(f"  Model: {decode(g.chModelName)}")
        print(f"  SN: {decode(g.chSerialNumber)}")
        print(f"  Name: {decode(g.chUserDefinedName)}")
    elif t == 4:
        u = dev.info.stUSB
        print(f"  Model: {decode(u.chModelName)}")
        print(f"  SN: {decode(u.chSerialNumber)}")
        print(f"  Name: {decode(u.chUserDefinedName)}")
        print(f"  Family: {decode(u.chFamilyName)}")

dll.MV_CC_Finalize()
