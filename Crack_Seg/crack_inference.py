
import os
import cv2
import torch
import time
import torchvision
import numpy as np
import onnxruntime
import torch.nn.functional as F

from UdpPackage import *
import socket
import math
from threading import Thread
from queue import Queue

# 语音播报模块导入
try:
    from VoiceBroadcast import Voice
    VOICE_MODULE_AVAILABLE = True
except ImportError:
    print("警告: VoiceBroadcast模块未找到，语音播报功能将被禁用")
    VOICE_MODULE_AVAILABLE = False

# GPIO控制模块
try:
    import Jetson.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    print("警告: Jetson.GPIO模块未找到，蜂鸣器/LED功能将被禁用")
    GPIO_AVAILABLE = False

# ══════════════════════════════════════════════════
# 蜂鸣器模块
# ══════════════════════════════════════════════════
# ── 配置（可按需修改）────────────────
ACTIVE_BUZZER = 31           # J41_BOARD_PIN31
BUZZER_ENABLED = False       # 蜂鸣器启用开关，默认为False（不启用）
BUZZER_ALARM_INTERVAL = 5.0  # 两次报警间的最小间隔，单位：秒
BUZZER_CONF_THRESHOLD = 0.8  # 触发蜂鸣器所需的最低置信度（0~1）
# 提示: 自定义蜂鸣器方法请在本模块末尾添加

# ── 内置方法（请勿修改）──────────────────
def init_buzzer():  # 初始化蜂鸣器GPIO
    if GPIO_AVAILABLE:
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(ACTIVE_BUZZER, GPIO.OUT, initial=GPIO.LOW)
        print("蜂鸣器初始化完成")
    else:
        print("GPIO不可用，蜂鸣器功能禁用")

def buzzer_on():  # 打开蜂鸣器
    if GPIO_AVAILABLE and BUZZER_ENABLED:
        GPIO.output(ACTIVE_BUZZER, GPIO.HIGH)
        print("蜂鸣器响起")
    elif not BUZZER_ENABLED:
        print("蜂鸣器已禁用，不会响起")

def buzzer_off():  # 关闭蜂鸣器
    if GPIO_AVAILABLE and BUZZER_ENABLED:
        GPIO.output(ACTIVE_BUZZER, GPIO.LOW)
        print("蜂鸣器关闭")

def buzzer_beep_twice():  # 蜂鸣器发出两声短鸣叫
    if not BUZZER_ENABLED:
        print("蜂鸣器已禁用，跳过鸣叫")
        return
    if GPIO_AVAILABLE:
        for i in range(2):
            buzzer_on()
            time.sleep(0.2)
            buzzer_off()
            if i < 1:
                time.sleep(0.1)
        print("蜂鸣器发出两声短鸣叫")

_last_buzzer_alarm_time = 0.0  # 内部状态：上次鸣叫时间戳，请勿手动修改

def buzzer_alarm(crack_count, max_conf):  # 高置信裂缝时鸣叫两声，按 INTERVAL 节流
    global _last_buzzer_alarm_time
    if crack_count <= 0 or max_conf < BUZZER_CONF_THRESHOLD:
        return
    now = time.time()
    if now - _last_buzzer_alarm_time < BUZZER_ALARM_INTERVAL:
        return
    buzzer_beep_twice()
    _last_buzzer_alarm_time = now

def set_buzzer_enabled(enabled):  # 设置蜂鸣器启用状态
    global BUZZER_ENABLED
    BUZZER_ENABLED = enabled
    status = "启用" if enabled else "禁用"
    print(f"蜂鸣器已{status}")

def get_buzzer_status():  # 获取当前蜂鸣器启用状态
    return BUZZER_ENABLED

# ── 在此处添加自定义蜂鸣器方法 ─────────────

# ══════════════════════════════════════════════════
# LED 模块
# ══════════════════════════════════════════════════
# ── 配置（可按需修改）────────────────
LEDR = 13  # J41_BOARD_PIN18 红色LED
LEDG = 15  # J41_BOARD_PIN13 绿色LED
LEDB = 18  # J41_BOARD_PIN15 蓝色LED
LED_ENABLED = False  # LED启用开关，默认为False（不启用）
# 提示: 自定义LED方法请在本模块末尾添加

# ── 内置方法（请勿修改）──────────────────
def init_led():  # 初始化LED RGB GPIO
    if GPIO_AVAILABLE:
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(LEDR, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(LEDG, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(LEDB, GPIO.OUT, initial=GPIO.LOW)
        print("LED RGB初始化完成")
    else:
        print("GPIO不可用，LED功能禁用")

def led_off():  # 关闭所有LED
    if GPIO_AVAILABLE and LED_ENABLED:
        GPIO.output(LEDR, GPIO.LOW)
        GPIO.output(LEDG, GPIO.LOW)
        GPIO.output(LEDB, GPIO.LOW)
        print("LED已关闭")
    elif not LED_ENABLED:
        print("LED已禁用，跳过关闭操作")

def led_red():  # 设置LED为红色（检测到裂缝时使用）
    if GPIO_AVAILABLE and LED_ENABLED:
        GPIO.output(LEDR, GPIO.HIGH)
        GPIO.output(LEDG, GPIO.LOW)
        GPIO.output(LEDB, GPIO.LOW)
        print("LED设置为红色 - 检测到裂缝")
    elif not LED_ENABLED:
        print("LED已禁用，跳过红色设置")

def led_green():  # 设置LED为绿色（预留接口，便于后续扩展使用）
    if GPIO_AVAILABLE and LED_ENABLED:
        GPIO.output(LEDR, GPIO.LOW)
        GPIO.output(LEDG, GPIO.HIGH)
        GPIO.output(LEDB, GPIO.LOW)
        print("LED设置为绿色")
    elif not LED_ENABLED:
        print("LED已禁用，跳过绿色设置")

def led_update(crack_count):  # 根据当前帧裂缝数量自动更新LED：有裂缝亮红，无裂缝熄灭
    if not LED_ENABLED:
        return
    if crack_count > 0:
        led_red()
    else:
        led_off()

def set_led_enabled(enabled):  # 设置LED启用状态
    global LED_ENABLED
    LED_ENABLED = enabled
    status = "启用" if enabled else "禁用"
    print(f"LED已{status}")
    if not enabled:
        led_off()

def get_led_status():  # 获取当前LED启用状态
    return LED_ENABLED

# ── 在此处添加自定义LED方法 ────────────────

# ══════════════════════════════════════════════════
# GPIO 清理（蜂鸣器 + LED 共用）
# ══════════════════════════════════════════════════
def cleanup_gpio():  # 清理GPIO资源
    if GPIO_AVAILABLE:
        if LED_ENABLED:
            led_off()
        GPIO.cleanup()
        print("GPIO资源已清理")

# ══════════════════════════════════════════════════
# 语音播报模块
# ══════════════════════════════════════════════════
# ── 配置（可按需修改）────────────────
VOICE_ENABLED = False         # 语音播报启用开关，默认为False
VOICE_VOLUME = 15             # 音量（0-30）
VOICE_TRACK_HIGH_CONF = 5     # 置信度 >= 阈值 时播放的曲目编号
VOICE_TRACK_LOW_CONF = 4      # 置信度 <  阈值 时播放的曲目编号
VOICE_CONF_THRESHOLD = 0.8    # 高/低置信分界（0~1）
VOICE_ALARM_INTERVAL = 5.0    # 两次播报间的最小间隔，单位：秒
# 提示: 自定义语音方法请在本模块末尾添加

# ── 内置方法（请勿修改）──────────────────────
_voice = None                 # 内部状态：语音模块对象，请勿手动修改
_last_voice_alarm_time = 0.0  # 内部状态：上次播报时间戳，请勿手动修改

def init_voice():  # 初始化语音播报模块
    global _voice
    if not VOICE_MODULE_AVAILABLE:
        print("语音模块不可用，跳过初始化")
        return False
    try:
        _voice = Voice("voice")
        _voice.set_Volume(VOICE_VOLUME)
        print("语音播报模块初始化完成")
        return True
    except Exception as e:
        print(f"语音播报模块初始化失败: {e}")
        _voice = None
        return False

def voice_play(track_number):  # 播放指定曲目
    if VOICE_ENABLED and _voice and track_number > 0:
        try:
            _voice.play_track(track_number)
        except Exception as e:
            print(f"语音播放失败: {e}")

def voice_alarm(crack_count, max_conf):  # 根据当前帧最高置信度选择曲目；5 秒节流
    global _last_voice_alarm_time
    if crack_count <= 0:
        return
    now = time.time()
    if now - _last_voice_alarm_time < VOICE_ALARM_INTERVAL:
        return
    track = VOICE_TRACK_HIGH_CONF if max_conf >= VOICE_CONF_THRESHOLD else VOICE_TRACK_LOW_CONF
    voice_play(track)
    _last_voice_alarm_time = now

def voice_stop():  # 停止语音播放
    if _voice:
        try:
            _voice.com_stop()
        except Exception:
            pass

def cleanup_voice():  # 清理语音模块资源
    global _voice
    if _voice:
        try:
            _voice.com_stop()
            _voice.ser.close()
            print("语音模块已关闭")
        except Exception:
            pass
        _voice = None

def set_voice_enabled(enabled):  # 设置语音播报启用状态
    global VOICE_ENABLED
    VOICE_ENABLED = enabled
    status = "启用" if enabled else "禁用"
    print(f"语音播报已{status}")
    if not enabled:
        voice_stop()

def get_voice_status():  # 获取语音播报启用状态
    return VOICE_ENABLED

# ── 在此处添加自定义语音方法 ─────────────────

# ══════════════════════════════════════════════════
# 调色板与通用工具
# ══════════════════════════════════════════════════
# 作用：检测/分割结果可视化时使用的颜色映射，以及全局缓存与坐标裁剪小工具。

# 全局缓存，避免重复创建ONNX会话
_onnx_session_cache = {}
_model_info_cache = {}
# 定义一个名为Colors的类，这个类是为了提供一种色彩调色板的方法
class Colors:
    # 构造函数，初始化一个新创建的对象（创建类实例时，此方法自动调用）
    def __init__(self):
        # 定义一组十六进制颜色代码
        hexs = ('FF3838', 'FF9D97', 'FF701F', 'FFB21D', 'CFD231', '48F90A', '92CC17', '3DDB86', '1A9334', '00D4BB',
                '2C99A8', '00C2FF', '344593', '6473FF', '0018EC', '8438FF', '520085', 'CB38FF', 'FF95C8', 'FF37C7')
        # 将十六进制颜色代码转换为RGB格式，并存储到palette列表中
        self.palette = [self.hex2rgb(f'#{c}') for c in hexs]
        # 记录调色板中颜色的数量
        self.n = len(self.palette)

    # 回调函数（创建类对象后，此对象可像函数一样被调用，执行调用__call__下操作）
    # 当Colors对象被调用时，执行此方法。 i表示要获取的颜色索引，bgr表示是否返回BGR格式
    def __call__(self, i, bgr=False):
        c = self.palette[int(i) % self.n]  # 从调色板中根据索引i获取颜色值，并通过取模运算确保索引不会超出范围
        return (c[2], c[1], c[0]) if bgr else c  # 返回RGB或BGR格式的颜色值。默认返回RGB格式。

    @staticmethod  # 静态方法不需要类的实例就可以被调用，并且它不能访问或修改类的实例变量
    # 将十六进制颜色代码转换为RGB格式
    def hex2rgb(h):
        return tuple(int(h[1 + i:1 + i + 2], 16) for i in (0, 2, 4))


def clip_coords(boxes, img_shape):
    # Clip bounding xyxy bounding boxes to image shape (height, width)
    boxes[:, 0].clamp_(0, img_shape[1])  # x1
    boxes[:, 1].clamp_(0, img_shape[0])  # y1
    boxes[:, 2].clamp_(0, img_shape[1])  # x2
    boxes[:, 3].clamp_(0, img_shape[0])  # y2


def resolve_onnx_model(base_dir):
    """按优先级查找 ONNX 模型：crack.onnx / seg.onnx（test_img 或脚本目录）。"""
    candidates = [
        os.path.join(base_dir, 'test_img', 'crack.onnx'),
        os.path.join(base_dir, 'test_img', 'seg.onnx'),
        os.path.join(base_dir, 'crack.onnx'),
        os.path.join(base_dir, 'seg.onnx'),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    test_img_dir = os.path.join(base_dir, 'test_img')
    raise FileNotFoundError(
        '未找到 ONNX 模型。请将模型放到以下任一位置：\n'
        f'  {os.path.join(test_img_dir, "crack.onnx")}\n'
        f'  {os.path.join(test_img_dir, "seg.onnx")}\n'
        f'PC 导出: python on2nx.py，再 scp 到 Jetson 的 {test_img_dir}/'
    )


# ══════════════════════════════════════════════════
# UDP 通信模块
# ══════════════════════════════════════════════════
# 作用：把检测画面/识别结果通过 UDP 推送给前端 AIotApp。
# 端口：8088 走画面帧，8089 走文本消息（识别结果）。
# 实现：画面帧走异步队列 + 后台线程发送；文本消息走同步发送。

dest_addr = ('127.0.0.1', 8088)
dest_addr2 = ('127.0.0.1', 8089)
udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# 异步发送队列（画面帧专用）
_send_queue = Queue(maxsize=3)
_send_thread = None
_send_running = False

def _async_send_worker():
    """后台线程：不断从队列取出图像字节并拆包发送。"""
    global _send_running
    while _send_running:
        try:
            img_bytes = _send_queue.get(timeout=0.1)
            if img_bytes is None:
                break
            packets = getUdpPackages(img_bytes)
            for packet in packets:
                udp_socket.sendto(packet.toNetBytes(), dest_addr)
            _send_queue.task_done()
        except Exception:
            # 队列超时/偶发异常不应终止线程
            pass

def start_async_sender():
    global _send_thread, _send_running
    if _send_thread is None or not _send_thread.is_alive():
        _send_running = True
        _send_thread = Thread(target=_async_send_worker, daemon=True)
        _send_thread.start()

def stop_async_sender():
    global _send_running
    _send_running = False
    if _send_thread:
        try:
            _send_queue.put_nowait(None)
        except Exception:
            pass
        _send_thread.join(timeout=1)

def send(img_bytes):
    # 保留同步发送接口，兼容单张图片模式
    packets = getUdpPackages(img_bytes)
    for packet in packets:
        udp_socket.sendto(packet.toNetBytes(), dest_addr)

def send_async(img_bytes):
    """非阻塞入队；队列满则丢弃当前帧。"""
    try:
        _send_queue.put_nowait(img_bytes)
    except Exception:
        pass

def send_msginfo(msginfo_bytes):
    packets = getUdpPackages(msginfo_bytes)
    for packet in packets:
        udp_socket.sendto(packet.toNetBytes(), dest_addr2)
max_packet_size = 60000
max_packet_size2 = 5
global_id = 0
global_id2 = 0
def getUdpPackages(bytes_data):
    global global_id
    global_id += 1 # 递增全局变量
    packets = []
    length=len(bytes_data)
    num_packets = math.ceil(length/ max_packet_size)
    for i in range(num_packets):
        start = i * max_packet_size
        end = min(start + max_packet_size, len(bytes_data))
        packet = UdpPackage(global_id, num_packets, i, end - start, bytes_data[start:end])

        packets.append(packet)
    return packets

def getUdpMsgInfoPackages(bytes_data):
    global global_id2
    global_id2 += 1 # 递增全局变量
    packets = []
    length=len(bytes_data)
    num_packets = math.ceil(length/ max_packet_size2)
    for i in range(num_packets):
        start = i * max_packet_size2
        end = min(start + max_packet_size2, len(bytes_data))
        packet = UdpPackage(global_id, num_packets, i, end - start, bytes_data[start:end])
        packets.append(packet)
    return packets

def image_to_byte_array(image_path):
    with open(image_path, 'rb') as image_file:
        image_data = image_file.read()
    return image_data

# ══════════════════════════════════════════════════
# 错检抑制（可按 Jetson 现场调参）
# ══════════════════════════════════════════════════
FILTER_ENABLED = True
# 放宽几何门槛：抑制电源线的责任交给下面更精准的「黑色圆形电源线判别器」，
# 这样既能滤掉电源线，又不会误杀细小/网状真裂缝（提高召回）。
MIN_CONF = 0.45              # 二次置信度门槛（原 0.65，过高会误杀真裂缝）
MIN_ASPECT_RATIO = 1.3       # 框长边/短边（原 2.0，过高会丢网状/龟裂裂缝）
MAX_MASK_FILL_RATIO = 0.65   # mask 像素/框面积，过滤过"实"的目标
ALARM_FRAMES = 3             # 连续 N 帧才 UDP 发「有」

# ── 可视化颜色（RGB，按 R,G,B 填写；OpenCV 画框用 BGR，自动转换）──
CRACK_COLOR_RGB = (255, 56, 56)       # 检测框 / mask 叠加色（默认红）
LABEL_TEXT_RGB = (255, 255, 255)      # 标签文字颜色（白）


def rgb_to_bgr(rgb):
    """RGB (R,G,B) -> OpenCV BGR (B,G,R)。"""
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


# ── 黑色圆形电源线判别器（针对普通黑色圆截面电源线）────────────
# 电源线的稳定「指纹」：颜色极暗且均匀 + 沿走向粗细均匀。
# 真裂缝几乎不可能同时满足，所以用「够黑 +（颜色均匀 或 宽度均匀）」判定为电源线并剔除。
CABLE_FILTER_ENABLED = True
CABLE_MAX_MEAN_V = 70        # mask 内平均亮度(V,0~255)低于此值视为「够黑」
CABLE_MAX_COLOR_STD = 28     # mask 内颜色标准差低于此值视为「颜色均匀」
CABLE_MAX_WIDTH_CV = 0.35    # 沿主轴宽度变异系数低于此值视为「粗细均匀」


def _mask_fill_ratio(mask, box_xyxy, model_input_shape, im0_shape):
    """计算 mask 在检测框内的填充率（0~1）。"""
    _, mh, mw = model_input_shape
    oh, ow = im0_shape[:2]
    gain = min(mh / oh, mw / ow)
    pad_w = (mw - ow * gain) / 2
    pad_h = (mh - oh * gain) / 2
    top = int(round(pad_h - 0.1))
    left = int(round(pad_w - 0.1))
    bottom = int(round(mh - pad_h + 0.1))
    right = int(round(mw - pad_w + 0.1))

    m = mask.detach().cpu().numpy().astype(np.float32)
    m_crop = m[top:bottom, left:right]
    if m_crop.size == 0:
        return 1.0
    m_resized = cv2.resize(m_crop, (ow, oh), interpolation=cv2.INTER_NEAREST)
    x1, y1, x2, y2 = (int(v) for v in box_xyxy)
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, ow), min(y2, oh)
    if x2 <= x1 or y2 <= y1:
        return 1.0
    roi = m_resized[y1:y2, x1:x2]
    box_area = max((x2 - x1) * (y2 - y1), 1)
    return float(roi.sum()) / box_area


def _mask_to_im0(mask, model_input_shape, im0_shape):
    """把模型输入空间(letterbox)下的 mask 还原成原图尺寸的 uint8 0/1 掩码。"""
    _, mh, mw = model_input_shape
    oh, ow = im0_shape[:2]
    gain = min(mh / oh, mw / ow)
    pad_w = (mw - ow * gain) / 2
    pad_h = (mh - oh * gain) / 2
    top = int(round(pad_h - 0.1))
    left = int(round(pad_w - 0.1))
    bottom = int(round(mh - pad_h + 0.1))
    right = int(round(mw - pad_w + 0.1))
    m = mask.detach().to(torch.uint8).cpu().numpy()
    m_crop = m[top:bottom, left:right]
    if m_crop.size == 0:
        return None
    return cv2.resize(m_crop, (ow, oh), interpolation=cv2.INTER_NEAREST)


def _width_cv_along_axis(mask_bin):
    """估算 mask 沿主轴的宽度变异系数(标准差/均值)：电源线粗细均匀 -> 值小。"""
    ys, xs = np.where(mask_bin > 0)
    if xs.size < 10:
        return 0.0
    # 用框的长边方向作为主轴：横向更宽则按列统计每列像素数，否则按行
    if (xs.max() - xs.min()) >= (ys.max() - ys.min()):
        counts = mask_bin.sum(axis=0)  # 每列的厚度
    else:
        counts = mask_bin.sum(axis=1)  # 每行的厚度
    counts = counts[counts > 0]
    if counts.size < 5:
        return 0.0
    mean = float(counts.mean())
    if mean <= 0:
        return 0.0
    return float(counts.std()) / mean


def is_black_cable(mask, box_xyxy, model_input_shape, im0_bgr):
    """判别目标是否为黑色圆形电源线。

    判据：mask 区域「够黑」(平均亮度低) 且 (「颜色均匀」或「粗细均匀」)。
    真裂缝内部是阴影+不规则路面纹理，几乎不可能同时满足，故不会误杀。
    """
    if not CABLE_FILTER_ENABLED or im0_bgr is None:
        return False
    mask_bin = _mask_to_im0(mask, model_input_shape, im0_bgr.shape)
    if mask_bin is None:
        return False
    # 仅在检测框范围内统计，减少背景干扰
    x1, y1, x2, y2 = (int(v) for v in box_xyxy)
    oh, ow = im0_bgr.shape[:2]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, ow), min(y2, oh)
    if x2 <= x1 or y2 <= y1:
        return False
    sub_mask = mask_bin[y1:y2, x1:x2].astype(bool)
    if not sub_mask.any():
        return False
    roi = im0_bgr[y1:y2, x1:x2]
    pixels_bgr = roi[sub_mask]
    if pixels_bgr.shape[0] < 10:
        return False

    # 1) 够黑：HSV 的 V 通道平均亮度
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mean_v = float(hsv[..., 2][sub_mask].mean())
    is_dark = mean_v < CABLE_MAX_MEAN_V

    # 2) 颜色均匀：BGR 三通道标准差的均值
    color_std = float(pixels_bgr.std(axis=0).mean())
    is_uniform_color = color_std < CABLE_MAX_COLOR_STD

    # 3) 粗细均匀：沿主轴宽度变异系数
    width_cv = _width_cv_along_axis(sub_mask.astype(np.uint8))
    is_uniform_width = width_cv < CABLE_MAX_WIDTH_CV

    # 够黑 且 (颜色均匀 或 粗细均匀) -> 判为电源线
    return is_dark and (is_uniform_color or is_uniform_width)


def filter_detections(det, masks, model_input_shape, im0_shape, im0_bgr=None, debug=False):
    """按置信度、长宽比、mask 填充率过滤假阳性，并剔除黑色圆形电源线。"""
    if not FILTER_ENABLED or len(det) == 0:
        return det, masks

    keep = []
    n_before = len(det)
    n_cable = 0
    for idx in range(len(det)):
        x1, y1, x2, y2, conf, cls = det[idx, :6].tolist()
        w = max(float(x2 - x1), 1.0)
        h = max(float(y2 - y1), 1.0)

        if conf < MIN_CONF:
            continue
        if max(w, h) / min(w, h) < MIN_ASPECT_RATIO:
            continue
        if _mask_fill_ratio(masks[idx], (x1, y1, x2, y2), model_input_shape, im0_shape) > MAX_MASK_FILL_RATIO:
            continue
        # 黑色圆形电源线判别：命中则剔除
        if is_black_cable(masks[idx], (x1, y1, x2, y2), model_input_shape, im0_bgr):
            n_cable += 1
            continue
        keep.append(idx)

    if debug and n_cable:
        print(f'[调试] 电源线判别剔除数={n_cable}')

    if debug and n_before != len(keep):
        print(f'[调试] 过滤前={n_before}, 过滤后={len(keep)}')

    if not keep:
        return det[:0], masks[:0]
    keep_t = torch.tensor(keep, device=det.device, dtype=torch.long)
    return det[keep_t], masks[keep_t]


def emit_alarm_udp(crack_count, consecutive_hits):
    """连续帧确认后再上报 UDP 识别结果。"""
    if crack_count > 0 and consecutive_hits >= ALARM_FRAMES:
        send_msginfo(bytes("有", encoding='utf-8'))
    else:
        send_msginfo(bytes("无", encoding='utf-8'))

# ══════════════════════════════════════════════════
# 主入口：输入分发与摄像头主循环
# ══════════════════════════════════════════════════
# 作用：根据 input_path 的类型（图片路径 / 'video'）分发到不同处理流程；
#      video 模式下负责摄像头采集、外设初始化、报警节流、画面回传与资源清理。

#检测输入路径格式
def check_input_path(input_path, onnx_model, conf_thres, iou_thres, save_path, model_device='cuda:0', show_preview=False, debug=False):
    if not os.path.isfile(onnx_model):
        raise FileNotFoundError(f'ONNX 模型不存在: {onnx_model}')

    # 检查输入路径是否以图片 .jpg、.jpeg或.png结尾，如果是图片执行下面操作
    if input_path.endswith(('.jpg', '.jpeg', '.png')):
        if not os.path.exists(save_path):# 如果文件夹不存在，则创建它
            os.makedirs(save_path)
        save_path = os.path.join(save_path, os.path.basename(input_path))  # 将保存图片的绝对路径设置为 指定路径与输入图片名的组合
        print('Inference: ', input_path)
        images = cv2.imread(input_path)   #读取图片

        #调用segment_object函数，执行图像的处理
        result_img, crack_count, max_conf = segment_object(
            images, onnx_model, model_device, conf_thres, iou_thres, save_path, debug=debug,
        )
        emit_alarm_udp(crack_count, ALARM_FRAMES if crack_count > 0 else 0)
        cv2.imwrite(save_path, result_img)   #保存最终绘制后的效果图

    elif input_path=='video':
        print(f'[模型] {onnx_model}')

        # 初始化摄像头
        cap = cv2.VideoCapture(0)   # 可以更改参数选择其他摄像头
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 摄像头缓冲区设为 1，只保留最新帧
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # 摄像头分辨率设为 640x480
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            print('无法打开摄像头!')
            return

        # 初始化蜂鸣器、LED和语音模块
        init_buzzer()
        init_led()
        if VOICE_ENABLED:
            init_voice()

        print("开始检测...")
        print(f"蜂鸣器状态: {'启用' if get_buzzer_status() else '禁用'}")
        print(f"LED状态: {'启用' if get_led_status() else '禁用'}")
        print(f"语音播报状态: {'启用' if get_voice_status() else '禁用'}")
        print("提示: 可以通过调用 set_buzzer_enabled(True) 启用蜂鸣器")
        print("提示: 可以通过调用 set_led_enabled(True) 启用LED")
        print("提示: 可以通过调用 set_voice_enabled(True) 启用语音播报")
        print("LED显示规则: 红色=检测到裂缝, 关灯=未检到")
        if show_preview:
            print("提示: 按空格键或 q 键退出预览窗口")
        else:
            print("提示: 按 Ctrl+C 退出（无本地预览窗口）")

        # 模型预热：先跑一帧，让 ONNX 完成首次初始化
        ret, frame = cap.read()
        if ret:
            _ = segment_object(
                frame, onnx_model, model_device, conf_thres, iou_thres, save_path, debug=debug,
            )
            print('模型预热完成')

        # 启动异步 UDP 发送线程
        start_async_sender()

        # 实时帧率统计
        prev_time = time.time()
        fps_smooth = 0.0

        # JPEG 编码参数：质量 70，兼顾画质与带宽
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 70]
        consecutive_hits = 0

        try:
            while True:
                ret, frame = cap.read()   # 从摄像头读取一帧图像
                if not ret:
                    print('无法读取摄像头帧')
                    break  # 退出循环，终止视频捕获

                # 调用segment_object函数，执行图像的处理
                result_img, crack_count, max_conf = segment_object(
                    frame, onnx_model, model_device, conf_thres, iou_thres, save_path, debug=debug,
                )

                if crack_count > 0:
                    consecutive_hits += 1
                else:
                    consecutive_hits = 0

                emit_alarm_udp(crack_count, consecutive_hits)

                # 外设报警：连续帧确认后再触发
                alarm_count = crack_count if consecutive_hits >= ALARM_FRAMES else 0
                alarm_conf = max_conf if consecutive_hits >= ALARM_FRAMES else 0.0
                led_update(alarm_count)
                buzzer_alarm(alarm_count, alarm_conf)
                voice_alarm(alarm_count, alarm_conf)

                if alarm_count > 0:
                    print(f"警告：检测到裂缝！数量: {alarm_count}, 最高置信度: {alarm_conf:.2f}")

                # 计算并在画面上叠加实时帧率
                curr_time = time.time()
                dt = curr_time - prev_time
                fps = 1.0 / dt if dt > 0 else 0.0
                prev_time = curr_time
                fps_smooth = 0.9 * fps_smooth + 0.1 * fps
                cv2.putText(result_img, f'FPS: {fps_smooth:.1f}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

                # 内存 JPEG 编码后通过异步 UDP 发送
                ok, img_encoded = cv2.imencode('.jpg', result_img, encode_params)
                if ok:
                    send_async(img_encoded.tobytes())

                if show_preview:
                    cv2.imshow('Crack Segmentation', result_img)
                    kk = cv2.waitKey(1) & 0xFF
                    if kk in (ord(' '), ord('q')):
                        break
        except KeyboardInterrupt:
            print("\n检测到Ctrl+C，正在退出...")
        finally:
            # 清理资源：先停异步发送，再释放摄像头与外设
            stop_async_sender()  # 停止异步发送
            cap.release()   # 释放摄像头资源
            cv2.destroyAllWindows()  # 关闭所有opencv窗口
            if BUZZER_ENABLED:
                buzzer_off()
            cleanup_voice()
            cleanup_gpio()
            print("程序已退出")

    else:
        print('输入非正确格式，重新输入！')


# ════════════════════════════════════════════════════════════
# 图像识别管线（ONNX 推理 + 后处理 + 可视化）
# ════════════════════════════════════════════════════════════
# 作用：从 ONNX 会话加载到检测+分割结果绘制的完整链路。
# 顺序：会话管理 → 前/后处理 → NMS → 掩码 → 缩放 → 可视化 → 整合 → 总入口。
# 对外只暴露 segment_object()，其余皆为内部步骤。

# ──────────────────────────────────────────────────
# ONNX 会话管理（带缓存）
# ──────────────────────────────────────────────────
# 作用：负责加载 ONNX 模型、协商 CUDA/CPU Provider、缓存 session 与输入尺寸，
#      避免每帧都重新创建会话导致显存抖动和反复编译。

# 创建 onnx 会话（带缓存，含 GPU/CPU Provider 选择与诊断打印）
def create_onnx_sesson(onnx, device):
    global _onnx_session_cache
    cache_key = f"{onnx}_{device}"

    # 如果已缓存，直接返回
    if cache_key in _onnx_session_cache:
        return _onnx_session_cache[cache_key]

    if not os.path.isfile(onnx):
        raise FileNotFoundError(f'ONNX 模型文件不存在: {onnx}')

    names = None       # 初始化模型类别names变量
    device_obj = torch.device(device)    # 创建一个设备对象，指定设备类型（CPU或CUDA）
    cuda = torch.cuda.is_available() and device_obj.type != 'cpu'   # 检查是否可用CUDA

    # 检查可用的执行提供者（不装 onnxruntime-gpu 时 CUDAExecutionProvider 不会出现在里面）
    available_providers = onnxruntime.get_available_providers()
    print(f"[ONNX诊断] 可用的执行提供者: {available_providers}")
    print(f"[ONNX诊断] CUDA是否可用: {cuda}")

    # 配置会话选项以优化性能
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = 4
    sess_options.inter_op_num_threads = 4

    if cuda and 'CUDAExecutionProvider' in available_providers:
        providers = [
            ('CUDAExecutionProvider', {
                'device_id': 0,
                'arena_extend_strategy': 'kNextPowerOfTwo',
                'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
                'cudnn_conv_algo_search': 'EXHAUSTIVE',
                'do_copy_in_default_stream': True,
            }),
            'CPUExecutionProvider'
        ]
        print("[ONNX诊断] 使用GPU推理 (CUDAExecutionProvider)")
    else:
        providers = ['CPUExecutionProvider']
        if cuda and 'CUDAExecutionProvider' not in available_providers:
            print("[ONNX警告] 检测到CUDA可用，但onnxruntime-gpu未安装!")
            print("[ONNX警告] 请运行: pip uninstall onnxruntime && pip install onnxruntime-gpu")
        print("[ONNX诊断] 使用CPU推理 (CPUExecutionProvider) —— 分割在CPU上会非常慢！")

    # 创建一个onnxruntime会话对象，使用优化后的会话选项和providers列表
    session = onnxruntime.InferenceSession(onnx, sess_options=sess_options, providers=providers)

    # 打印实际使用的执行提供者（确认 provider 真的生效）
    print(f"[ONNX诊断] 实际使用的执行提供者: {session.get_providers()}")

    output_names = [x.name for x in session.get_outputs()]   # 获取onnx模型的输出名称
    meta = session.get_modelmeta().custom_metadata_map  # 获取模型的元数据（metadata）
    if 'stride' in meta:
        # 如果元数据中有'stride'键，则获取其值并分别赋值给stride和类别names变量
        stride, names = int(meta['stride']), eval(meta['names'])

    # 缓存结果
    _onnx_session_cache[cache_key] = (session, output_names, names)
    return session, output_names, names  # 返回创建的会话对象、输出名称和names变量（如果存在的话）

# 获取模型输入尺寸（带缓存）
def get_input_details(onnx, device):
    global _model_info_cache
    cache_key = f"{onnx}_{device}"
    
    # 如果已缓存，直接返回
    if cache_key in _model_info_cache:
        return _model_info_cache[cache_key]
    
    # 调用create_onnx_sesson函数来创建一个onnx会话
    session, output_names, names = create_onnx_sesson(onnx, device)
    model_inputs = session.get_inputs()  # 获取onnx模型的输入信息
    input_shape = model_inputs[0].shape  # 获取第一个输入的形状信息
    # 从形状信息中提取输入的高度和宽度
    input_height = input_shape[2]  # 获取输入的高度
    input_width = input_shape[3]  # 获取输入的宽度
    
    # 缓存结果
    result = (input_height, input_width, session, output_names, names)
    _model_info_cache[cache_key] = result
    return result  # 返回输入的高度、宽度、会话对象、输出名称和类别names变量

# ──────────────────────────────────────────────────
# 模型前处理与推理
# ──────────────────────────────────────────────────
# 作用：把 BGR 原图缩放/letterbox 成模型输入张量，再喂给 ONNX 推理。
#      推理路径优先尝试 CUDA IO Binding，失败时退化为普通路径。

# 前处理：将原图 letterbox 后转为 (1, 3, H, W) 的 GPU tensor
def prepare_input(img, onnx, device):

    # 获取模型的输入尺寸(高、宽)、会话、输出名称和类别names（已缓存）
    input_height, input_width, session, output_names, names = get_input_details(onnx, device)

    shape = img.shape[:2] # 获取图像的形状（高度和宽度）
    new_shape = (input_width, input_height)# 设置新的图像尺寸(onnx模型输入的尺寸)

    # 计算图像间缩放比例（新尺寸 / 原尺寸）
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # 计算填充宽度和高度
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r)) # 不加padding（填充）的新的宽度和高度
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # 宽度和高度的padding值

    # 将padding填充值均分到两侧
    dw /= 2
    dh /= 2

    im = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR) # 使用线性插值进行缩放
    # 为图像添加边框，使其与模型的输入尺寸相匹配
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)) # 填充边框多余的部分

    im = im.transpose((2, 0, 1))[::-1]  # HWC(BGR) -> CHW(RGB)
    im = np.ascontiguousarray(im)  # 连续内存，torch 需要

    # 转为 tensor 并携到指定 device，归一化到 [0, 1]
    im = torch.from_numpy(im).to(device).float() / 255.0
    if im.ndim == 3:
        im = im[None]
    return im, session, output_names, names  # 返回 GPU tensor、会话、输出名称和类别名称

# 将NumPy数组转换为PyTorch张量
def from_numpy(x, device):
    # 如果输入是numpy数组，则将其转换为pytorch张量并移动到指定设备上，否则直接返回输入
    return torch.from_numpy(x).to(device) if isinstance(x, np.ndarray) else x

# 模型推理：优先使用 CUDA IO Binding，不可用时退化到普通路径
def inference(im, session, output_names, device):
    # 先落到 numpy 以喂给 onnxruntime（ORT 输入仍需要 numpy）
    if isinstance(im, torch.Tensor):
        im = im.cpu().numpy()

    # 检查是否支持 CUDA IO Binding
    providers = session.get_providers()
    use_io_binding = 'CUDAExecutionProvider' in providers

    if use_io_binding:
        try:
            io_binding = session.io_binding()
            im_contiguous = np.ascontiguousarray(im)
            input_name = session.get_inputs()[0].name

            # 把输入直接绑定到 CUDA 上，避免默认的 host<->device 拷贝
            input_ort = onnxruntime.OrtValue.ortvalue_from_numpy(im_contiguous, 'cuda', 0)
            io_binding.bind_ortvalue_input(input_name, input_ort)

            # 将所有输出也绑定到 CUDA
            for output in session.get_outputs():
                io_binding.bind_output(output.name, 'cuda', 0)

            session.run_with_iobinding(io_binding)
            outputs = io_binding.copy_outputs_to_cpu()

            if len(outputs) == 1:
                return from_numpy(outputs[0], device)
            return [from_numpy(x, device) for x in outputs]
        except Exception:
            # IO Binding 在部分版本/模型上可能失败，回退普通路径
            pass

    # 普通推理路径
    y = session.run(output_names, {session.get_inputs()[0].name: im})

    if isinstance(y, (list, tuple)):
        return from_numpy(y[0], device) if len(y) == 1 else [from_numpy(x, device) for x in y]

# ──────────────────────────────────────────────────
# 检测后处理：坐标转换与 NMS
# ──────────────────────────────────────────────────
# 作用：把模型输出的候选框做坐标格式转换，再用非极大值抑制（NMS）剔除重叠框。

# 将bounding box (x, y, w, h)转换为(x1, y1, x2, y2)
def xywh2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x) # 创建一个与输入x同形状的数组y，用于存储转换后的结果
    # 左上角坐标为: x - w/2和y - h/2
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    # 右下角坐标为: x + w/2和y + h/2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y



# 使用NMS （非极大值抑制）进行过滤重叠的一些多余框
# 只保留满足IOU阈值的预测框和类别置信度最高的框
@torch.no_grad()
def non_max_suppression(prediction, conf_thres, iou_thres, nm=0, yolo_v8=False):
    # 验证置信度阈值和IoU阈值是否在有效范围内
    assert 0 <= conf_thres <= 1, f'Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0'
    assert 0 <= iou_thres <= 1, f'Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0'

    # 设置最大框宽和最大非最大抑制数
    bs = prediction.shape[0]  # 获取batch-size
    if yolo_v8:
        # YOLOv8: 4(box) + nc(cls) + nm(mask)，无单独 objectness
        nc = prediction.shape[2] - nm - 4
        mi = 4 + nc
        xc = prediction[..., 4:mi].amax(-1) > conf_thres
    else:
        # YOLOv5: 4(box) + 1(obj) + nc(cls) + nm(mask)
        nc = prediction.shape[2] - nm - 5
        mi = 5 + nc
        xc = prediction[..., 4] > conf_thres

    max_wh = 7680  # 设置最大框的宽度和高度
    max_nms = 30000  # 设置NMS的最大框数
    max_det = 100   # 降低最大检测数量以提升分割后处理速度（分割每个det都要做mask矩阵乘+插值）

    # 创建一个输出列表，其中每个元素都是一个全零的张量（将用于存储经过NMS处理后的检测结果）
    output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs

    # 遍历预测结果列表
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]  # 根据置信度阈值过滤预测框

        # 早期退出：没有候选框直接跳过，避免后面走无意义的空张量运算
        if not x.shape[0]:
            continue

        if not yolo_v8:
            # YOLOv5：类别置信度与 objectness 相乘
            x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        box = xywh2xyxy(x[:, :4])  # 将bounding box坐标格式 由(x, y, w, h)转换为(x1, y1, x2, y2)
        mask = x[:, mi:]  # mask 系数列

        cls_start = 4 if yolo_v8 else 5
        conf, j = x[:, cls_start:mi].max(1, keepdim=True)  # 最大类别置信度与索引
        x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres]  # 拼接并筛选

        # 检查框的数量
        n = x.shape[0]
        if not n:  # 如果没有框
            continue

        # 先限制数量再排序，避免对超大候选集做完整 argsort
        if n > max_nms:
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]
        else:
            x = x[x[:, 4].argsort(descending=True)]

        # 使用批处理方式的非极大值抑制（NMS）
        c = x[:, 5:6] * max_wh  # 计算类别偏移量，乘以max_wh
        boxes, scores = x[:, :4] + c, x[:, 4]  # 更新框的坐标，并取出置信度
        i = torchvision.ops.nms(boxes, scores, iou_thres)  # 进行非极大值抑制（NMS）
        i = i[:max_det]    # 限制检测数量
        output[xi] = x[i]  # 将满足条件的框添加到输出列表中
    return output   #返回最终NMS后的boundingbox

# ──────────────────────────────────────────────────
# 分割掩码处理
# ──────────────────────────────────────────────────
# 作用：根据预测的 mask 系数与 prototype，生成与原图对齐的二值掩码，并按检测框裁剪。

# 生成裁剪后的掩码
def crop_mask(masks, boxes):
    n, h, w = masks.shape  # 获取掩码的形状，n是掩码的数量，h和w是掩码的高度和宽度
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)  # 将边界框切分成四个部分，分别是x1、y1、x2和y2
    r = torch.arange(w, device=masks.device, dtype=x1.dtype)[None, None, :]  # 创建一个从0到w-1的整数序列，形状是(1, w, 1)，表示行的索引
    c = torch.arange(h, device=masks.device, dtype=x1.dtype)[None, :, None]  # 创建一个从0到h-1的整数序列，形状是(h, 1, 1)，表示列的索引

    # 使用逻辑运算和掩码进行乘法操作，生成裁剪后的掩码
    # 如果行的索引在x1和x2之间，并且列的索引在y1和y2之间，则对应的掩码元素为1，否则为0
    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))

# 处理掩码和边界框数据
def process_mask(protos, masks_in, bboxes, shape):
    c, mh, mw = protos.shape # 获取protos的通道数、高度和宽度
    ih, iw = shape   # 获取输入图像的高度和宽度
    # 使用矩阵乘法和sigmoid激活函数处理掩码
    masks = (masks_in @ protos.float().view(c, -1)).sigmoid().view(-1, mh, mw)

    downsampled_bboxes = bboxes.clone() # 创建一个与原始bbox相同的新变量，用于后续的下采样操作
    # 根据新的尺寸重新调整bbox的x坐标范围
    downsampled_bboxes[:, 0] *= mw / iw
    downsampled_bboxes[:, 2] *= mw / iw
    # 根据新的尺寸重新调整bbox的y坐标范围
    downsampled_bboxes[:, 3] *= mh / ih
    downsampled_bboxes[:, 1] *= mh / ih

    # 对下采样后的掩码进行裁剪操作
    masks = crop_mask(masks, downsampled_bboxes)
    # 对掩码进行上采样操作，使用双线性插值方法
    masks = F.interpolate(masks[None], shape, mode='bilinear', align_corners=False)[0]
    return masks.gt_(0.5)   # 返回大于0.5的掩码部分，即只保留掩码中大于0.5的值，其余为0

# ──────────────────────────────────────────────────
# 框 / 掩码缩放与裁剪
# ──────────────────────────────────────────────────
# 作用：把 letterbox 输入空间下的框/掩码还原到原图坐标系，并裁剪到合法范围。

# 将边界框裁剪到图像形状
def clip_boxes(boxes, shape):
    boxes[..., 0].clamp_(0, shape[1])  # 裁剪x1坐标，使其不超过图像的宽度
    boxes[..., 1].clamp_(0, shape[0])  # 裁剪y1坐标，使其不超过图像的高度
    boxes[..., 2].clamp_(0, shape[1])  # 裁剪x2坐标，使其不超过图像的宽度
    boxes[..., 3].clamp_(0, shape[0])  # 裁剪y2坐标，使其不超过图像的高度



def scale_boxes(img1_shape, boxes, img0_shape):
    # 计算缩放比例（新的图像尺寸除以原始图像尺寸的最小值）
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
    pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # 计算水平和垂直方向上的填充值，以保持原始图像的宽高比。

    boxes[..., [0, 2]] -= pad[0]  # 将边界框在x方向上减去水平填充值，以进行水平居中
    boxes[..., [1, 3]] -= pad[1]  # 将边界框在y方向上减去垂直填充值，以进行垂直居中。
    boxes[..., :4] /= gain        # 将边界框的宽度和高度缩放到目标图像的尺寸
    clip_boxes(boxes, img0_shape)  # 将边界框裁剪到图像形状
    return boxes

# 融合后的图像调整到与原始图像相同的尺寸和通道顺序
def scale_image(im1_shape, masks, im0_shape):
    # 计算缩放比例 （新的图像尺寸除以原始图像尺寸的最小值）
    gain = min(im1_shape[0] / im0_shape[0], im1_shape[1] / im0_shape[1])  # gain  = old / new
    pad = (im1_shape[1] - im0_shape[1] * gain) / 2, (im1_shape[0] - im0_shape[0] * gain) / 2  # 计算水平和垂直方向上的填充值，以保持原始图像的宽高比

    top, left = int(pad[1]), int(pad[0]) # 提取裁剪的起始位置（左上角）
    bottom, right = int(im1_shape[0] - pad[1]), int(im1_shape[1] - pad[0])  # 提取裁剪的结束位置（右下角）
    masks = masks[top:bottom, left:right]  # 根据裁剪的起始和结束位置，对掩膜进行裁剪
    masks = cv2.resize(masks, (im0_shape[1], im0_shape[0])) # 将裁剪后的掩膜调整到目标图像的尺寸
    # cv2.imshow('aa',masks)
    # cv2.waitKey(0)
    return masks   # 返回绘制好mask的图像


# ──────────────────────────────────────────────────
# 掩码可视化（GPU / CPU 双路径）
# ──────────────────────────────────────────────────
# 作用：把分割掩码以半透明方式叠加到原图。
#      GPU 路径保留兼容；实际主循环用更稳更快的 CPU 路径 masks_plot_cpu。

# 绘制图像的掩码（GPU 路径）
def masks_plot(im, masks, colors, im_gpu, alpha=0.5):
    # 掩码为空时直接返回
    if masks is None or len(masks) == 0:
        return

    # 保证 im_gpu 为 torch.Tensor
    if not isinstance(im_gpu, torch.Tensor):
        im_gpu = torch.as_tensor(np.ascontiguousarray(im_gpu), device=masks.device)

    # 将颜色列表转换为tensor，并确保其设备与im_gpu相同
    colors = torch.tensor(colors, device=im_gpu.device, dtype=torch.float32) / 255.0
    colors = colors[:, None, None]  # 扩展维度用于广播

    masks = masks.unsqueeze(3)  # 扩 dim 与颜色广播
    masks_color = masks * (colors * alpha)  # 按 alpha 上色

    inv_alph_masks = (1 - masks * alpha).cumprod(0)  # 反向 alpha 累乘
    mcs = (masks_color * inv_alph_masks).sum(0) * 2  # 聚合

    im_gpu = im_gpu.flip(dims=[0])  # BGR<->RGB
    im_gpu = im_gpu.permute(1, 2, 0).contiguous()  # CHW -> HWC
    im_gpu = im_gpu * inv_alph_masks[-1] + mcs     # 融合
    im_mask = (im_gpu * 255).byte().cpu().numpy()  # 下载到 CPU

    try:
        im[:] = scale_image(im_gpu.shape, im_mask, im.shape)
    except TypeError:
        pass


# 绘制图像的掩码（CPU 路径）
# 只做一次 mask 的 GPU->CPU 下载，然后在 CPU 上用 cv2 做颜色叠加。
def masks_plot_cpu(im0, masks, colors_bgr, model_input_shape, alpha=0.5):
    # masks: (N, H_in, W_in) 的 bool/float tensor（已经过 gt(0.5) 或可再二值化）
    # colors_bgr: [(B, G, R), ...]，长度 = N
    # model_input_shape: (C, H_in, W_in) 模型输入尺寸（letterbox 后）
    # im0: 原图 BGR，ndarray (H0, W0, 3)
    if masks is None or len(masks) == 0 or len(colors_bgr) == 0:
        return im0

    # 一次 GPU->CPU 下载，得到 uint8 的 0/1 掩码
    masks_np = masks.detach().to(torch.uint8).cpu().numpy()

    # 计算 letterbox 的裁剪区域，从模型输入尺寸还原到原图尺寸
    _, mh, mw = model_input_shape[0], model_input_shape[1], model_input_shape[2]
    oh, ow = im0.shape[:2]
    gain = min(mh / oh, mw / ow)
    pad_w = (mw - ow * gain) / 2
    pad_h = (mh - oh * gain) / 2
    top = int(round(pad_h - 0.1))
    left = int(round(pad_w - 0.1))
    bottom = int(round(mh - pad_h + 0.1))
    right = int(round(mw - pad_w + 0.1))

    overlay = im0.copy()
    for m, color in zip(masks_np, colors_bgr):
        m_crop = m[top:bottom, left:right]
        if m_crop.size == 0:
            continue
        m_resized = cv2.resize(m_crop, (ow, oh), interpolation=cv2.INTER_NEAREST)
        mask_bool = m_resized.astype(bool)
        if not mask_bool.any():
            continue
        overlay[mask_bool] = color

    # 一次性融合
    cv2.addWeighted(overlay, alpha, im0, 1 - alpha, 0, dst=im0)
    return im0


# ──────────────────────────────────────────────────
# 检测框可视化
# ──────────────────────────────────────────────────
# 作用：在结果图上画检测框 + 类别标签 + 置信度文字。

# 绘制框和标签
def box_label(im, box, save_path, label='', color=(128, 128, 128), txt_color=(255, 255, 255)):
    p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))  # 根据box坐标定义矩形的起始和结束点p1和p2
    lw = 3 or max(round(sum(im.shape) / 2 * 0.003), 2)   # 线宽计算，基于图像的尺寸和比例
    cv2.rectangle(im, p1, p2, color, thickness=lw, lineType=cv2.LINE_AA)   # 在图像上绘制矩形框，使用定义的color颜色，线宽为lw

    tf = max(lw - 1, 1)  # 更新线宽为lw-1或1
    w, h = cv2.getTextSize(label, 0, fontScale=lw / 3, thickness=tf)[0]  # 计算文本的宽度和高度

    # 判断文本是在矩形框外部还是内部，计算新的p2坐标
    outside = p1[1] - h >= 3
    p2 = p1[0] + w, p1[1] - h - 3 if outside else p1[1] + h + 3

    # 在图像上绘制文本的背景矩形，颜色与之前绘制的矩形相同,填充方式为-1（填充）
    cv2.rectangle(im, p1, p2, color, -1, cv2.LINE_AA)  #填充框文字部分

    # 在图像上绘制文本，位置为p1，颜色为txt_color，线宽为tf
    cv2.putText(im,
                label, (p1[0], p1[1] - 2 if outside else p1[1] + h + 2),
                0,
                lw / 3,
                txt_color,
                thickness=tf,
                lineType=cv2.LINE_AA)
    # cv2.imwrite(save_path,im)   # 将处理后的图像保存到指定的路径


# ──────────────────────────────────────────────────
# 检测 + 分割整合后处理
# ──────────────────────────────────────────────────
# 作用：串起 NMS、掩码生成、缩放、绘制、UDP 上报，并向主循环返回 (绘制后图像, 裂缝数量)。

# 后处理：NMS + 掩码生成 + 坐标缩放 + 绘制 + UDP 上报
def process_box_output(pred, proto, im, conf_thres, iou_thres, image, save_path, names, device, retina_masks=False, debug=False):
    box_color_bgr = rgb_to_bgr(CRACK_COLOR_RGB)
    text_color_bgr = rgb_to_bgr(LABEL_TEXT_RGB)

    if debug:
        pshape = tuple(pred.shape) if hasattr(pred, 'shape') else pred
        pshape2 = tuple(proto.shape) if hasattr(proto, 'shape') else proto
        print(f'[调试] pred shape={pshape}, proto shape={pshape2}')

    # 1、检测部分后处理（YOLOv8 分割 ONNX）
    pred = non_max_suppression(pred, conf_thres, iou_thres, nm=32, yolo_v8=True)

    if debug:
        print(f'[调试] NMS 后 det数={[len(d) for d in pred]}')

    # 遍历预测结果列表
    for i, det in enumerate(pred):
        im0 = image.copy()  # 复制原始图像

        if len(det):
            n_before_filter = len(det)
            # 2、分割部分后处理：生成掩码（仍然在 GPU 上做矩阵乘+sigmoid+插值）
            masks = process_mask(proto[i], det[:, 6:], det[:, :4], im.shape[2:])
            # 根据原始图像的大小重新调整预测框的大小（inplace 修改 det）
            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

            det, masks = filter_detections(
                det, masks, im.shape[1:], im0.shape, im0_bgr=im0, debug=debug,
            )

            if debug and n_before_filter != len(det):
                print(f'[调试] scale后过滤: {n_before_filter} -> {len(det)}')

            if len(det):
                # 一次性把 det 下载到 CPU，消除下面两处循环里的 GPU->CPU 同步
                det_cpu = det[:, :6].detach().cpu().numpy()

                # 分割掩码叠加：走 CPU 路径（更稳更快，无 numpy/tensor 类型坑）
                colors_bgr = [box_color_bgr] * len(det_cpu)
                masks_plot_cpu(im0, masks, colors_bgr, model_input_shape=im.shape[1:])

                # 绘制框和标签（反向遍历，保持与原逻辑一致）
                for row in det_cpu[::-1]:
                    x1, y1, x2, y2, conf, cls = row
                    c = int(cls)
                    cls_name = names[c] if names else 'crack'
                    label = f'{cls_name} {conf:.2f}'
                    box_label(
                        im0, (x1, y1, x2, y2), save_path, label,
                        color=box_color_bgr, txt_color=text_color_bgr,
                    )
                max_conf = float(det_cpu[:, 4].max())
                return im0, len(det_cpu), max_conf

        return im0, 0, 0.0



# ──────────────────────────────────────────────────
# 总流程入口
# ──────────────────────────────────────────────────
# 作用：单帧推理的统一入口 = 前处理 + 推理 + 后处理，对外只暴露这一个函数即可。

#yolov8 检测+分割总流程
def segment_object(image, onnx_model, device, conf_thres, iou_thres, save_path, debug=False):
    # 前处理
    im,session,output_names,names = prepare_input(image,onnx_model,device)

    #模型推理
    pred, proto = inference(im,session,output_names,device)

    # YOLOv8 ONNX 输出为 [B, C, N]，需转为 [B, N, C] 供 NMS 使用
    if isinstance(pred, torch.Tensor) and pred.ndim == 3 and pred.shape[1] < pred.shape[2]:
        pred = pred.transpose(1, 2)

    # 后处理
    img_output, crack_count, max_conf = process_box_output(
        pred, proto, im, conf_thres, iou_thres, image, save_path, names, device, debug=debug,
    )
    return img_output, crack_count, max_conf


# ════════════════════════════════════════════════════════════
# 图像识别管线 END
# ════════════════════════════════════════════════════════════


if __name__ == '__main__':
    # 以本脚本所在目录为基准，定位模型与结果目录
    HERE = os.path.dirname(os.path.abspath(__file__))

    # img_path = os.path.join(HERE, 'test_img', 'crack_test.jpg')  # 单张图片测试时使用
    img_path = r'video'   # 启用本地摄像头

    conf_thres = 0.65   # conf置信度阈值（提高可降低错检）
    iou_thres = 0.45    # iou阈值
    save_path = os.path.join(HERE, 'test_result')  # 结果图片保存目录
    model_device = 'cuda:0'
    show_preview = False  # Jetson 无界面；本地调试可改 True
    debug = False         # 设为 True 可打印 pred shape / NMS det 数量

    try:
        onnx_model = resolve_onnx_model(HERE)
    except FileNotFoundError as e:
        print(e)
        raise SystemExit(1)

    #检查输入路径的格式，并执行分割代码
    check_input_path(
        img_path, onnx_model, conf_thres, iou_thres, save_path, model_device,
        show_preview=show_preview, debug=debug,
    )
