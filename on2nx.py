"""seg.pt 导出 ONNX，并复制到 Crack_Seg/test_img/（crack.onnx + seg.onnx 双份，兼容自动查找）。"""
import os
import shutil
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'seg.pt')
OUT_DIR = os.path.join(HERE, 'Crack_Seg', 'test_img')

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f'未找到 {MODEL_PATH}，请将 seg.pt 放在仓库根目录。')

os.makedirs(OUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)
onnx_path = model.export(format='onnx', imgsz=640, simplify=True)
onnx_path = os.path.abspath(onnx_path)

for name in ('crack.onnx', 'seg.onnx'):
    dest = os.path.join(OUT_DIR, name)
    shutil.copy(onnx_path, dest)
    print(f'已复制: {dest}')

print('完成。Jetson 上将 Crack_Seg 目录同步后运行: python3 crack_inference.py')
