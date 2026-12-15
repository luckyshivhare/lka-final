
import os
import glob
import time
import cv2
import torch
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION
# ==========================================

CHECKPOINT = r"runs\multi\bdd_laptop\weights\best.pt"

IMAGE_DIR = (
    r"archive\bdd100k\bdd100k\images\10k\test"
)

IMAGE_SIZE = 640
WARMUP = 20
ITERATIONS = 100

DEVICE = 0

# ==========================================
# 2. CHECK CUDA
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

# ==========================================
# 3. LOAD IMAGE
# ==========================================

image_files = sorted(
    glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))
)

if not image_files:
    raise FileNotFoundError("No JPG images found!")

image_path = image_files[0]

image = cv2.imread(image_path)

if image is None:
    raise RuntimeError("Image could not be loaded!")

print("\nSelected image:", image_path)
print("Image shape:", image.shape)

# ==========================================
# 4. LOAD MODEL
# ==========================================

print("\nLoading trained model...")

yolo = YOLO(CHECKPOINT)

net = yolo.model
layers = net.model

net.eval()
net.to("cuda:0")

print("Model:", net.__class__.__name__)
print("Total layers:", len(layers))

# ==========================================
# 5. DEFINE LAYER GROUPS
# ==========================================

groups = {
    "Shared Backbone (0-9)": list(range(0, 10)),
    "Detection Neck (10-21)": list(range(10, 22)),
    "Detection Head (34)": [34],
    "Lane Neck (22-33)": list(range(22, 34)),
    "Lane Head (35)": [35],
}

# ==========================================
# 6. CUDA EVENT HOOKS
# ==========================================

events = defaultdict(list)
active_events = {}

def make_pre_hook(index):

    def pre_hook(module, inputs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        active_events[index] = (start, end)

    return pre_hook


def make_post_hook(index):

    def post_hook(module, inputs, output):

        start, end = active_events.pop(index)

        end.record()

        events[index].append((start, end))

    return post_hook


handles = []

for index, layer in enumerate(layers):

    handles.append(
        layer.register_forward_pre_hook(
            make_pre_hook(index)
        )
    )

    handles.append(
        layer.register_forward_hook(
            make_post_hook(index)
        )
    )

# ==========================================
# 7. WARMUP
# ==========================================

print("\nStarting warmup...")

for i in range(WARMUP):

    yolo.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=0.25,
        iou=0.45,
        device=DEVICE,
        half=True,
        verbose=False,
        save=False
    )

torch.cuda.synchronize()

events.clear()

print("Warmup completed:", WARMUP)

# ==========================================
# 8. BENCHMARK
# ==========================================

print("\nBenchmarking started...")

total_start = time.perf_counter()

for i in range(ITERATIONS):

    yolo.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=0.25,
        iou=0.45,
        device=DEVICE,
        half=True,
        verbose=False,
        save=False
    )

torch.cuda.synchronize()

total_end = time.perf_counter()

for handle in handles:
    handle.remove()

# ==========================================
# 9. CALCULATE LAYER LATENCY
# ==========================================

print("\n" + "=" * 65)
print("       STAGE-WISE GPU LATENCY REPORT")
print("=" * 65)

layer_times = {}

for index, recorded in events.items():

    total_ms = sum(
        start.elapsed_time(end)
        for start, end in recorded
    )

    layer_times[index] = total_ms / ITERATIONS


group_times = {}

for name, indices in groups.items():

    value = sum(
        layer_times.get(index, 0.0)
        for index in indices
    )

    group_times[name] = value

    print(f"{name:<35} {value:>10.3f} ms")

# ==========================================
# 10. TOTAL MODEL LATENCY
# ==========================================

model_gpu_ms = sum(layer_times.values())

wall_ms = (
    (total_end - total_start)
    * 1000 / ITERATIONS
)

fps = 1000 / wall_ms

print("-" * 65)

print(
    f"{'Sum of all layer GPU timings':<35}"
    f"{model_gpu_ms:>10.3f} ms"
)

print(
    f"{'Predict wall-clock latency':<35}"
    f"{wall_ms:>10.3f} ms"
)

print(
    f"{'Predict throughput':<35}"
    f"{fps:>10.2f} FPS"
)

print("=" * 65)

print("\nBenchmark completed successfully.")
