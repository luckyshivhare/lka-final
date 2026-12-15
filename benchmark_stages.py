
import os
import glob
import time
import cv2
import torch
import numpy as np
import types

from collections import defaultdict
from ultralytics import YOLO
from tools.run_lanedet import extract_lanes


# ============================================================
# 1. CONFIGURATION
# ============================================================

CHECKPOINT = r"runs\multi\bdd_laptop\weights\best.pt"

IMAGE_DIR = r"archive\bdd100k\bdd100k\images\10k\test"

IMAGE_SIZE = 640
CONF = 0.25
IOU = 0.45

WARMUP = 20
ITERATIONS = 100

DEVICE = 0

# ============================================================
# 2. CUDA CHECK
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

print("=" * 65)
print("       A-YOLOM-S COMPLETE STAGE BENCHMARK")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)


# ============================================================
# 3. LOAD TEST IMAGE
# ============================================================

files = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))

if not files:
    raise FileNotFoundError("No test images found!")

image_path = files[0]
image = cv2.imread(image_path)

if image is None:
    raise RuntimeError("Image loading failed!")

print("\nImage:", image_path)
print("Image shape:", image.shape)


# ============================================================
# 4. LOAD MODEL
# ============================================================

print("\nLoading model...")

yolo = YOLO(CHECKPOINT)

net = yolo.model
net.eval()
net.to("cuda:0")

layers = net.model

print("Model:", net.__class__.__name__)
print("Layers:", len(layers))


# ============================================================
# 5. LAYER GROUPS
# ============================================================

groups = {
    "Shared Backbone": range(0, 10),
    "Detection Neck": range(10, 22),
    "Detection Head": [34],
    "Lane Neck": range(22, 34),
    "Lane Head": [35],
}

# ============================================================
# 6. GPU EVENT HOOKS
# ============================================================

layer_events = defaultdict(list)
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

        layer_events[index].append((start, end))

    return post_hook


handles = []

for index, layer in enumerate(layers):

    handles.append(
        layer.register_forward_pre_hook(make_pre_hook(index))
    )

    handles.append(
        layer.register_forward_hook(make_post_hook(index))
    )


# ============================================================
# 7. INITIALIZE PREDICTOR
# ============================================================

print("\nInitializing predictor...")

# First call initializes the predictor.
# This call is NOT included in benchmark measurements.

result = yolo.predict(
    source=image,
    imgsz=IMAGE_SIZE,
    conf=CONF,
    iou=IOU,
    device=DEVICE,
    half=True,
    verbose=False,
    save=False
)

torch.cuda.synchronize()

predictor = yolo.predictor

if predictor is None:
    raise RuntimeError("Predictor initialization failed!")

print("Predictor:", predictor.__class__.__name__)

if not hasattr(predictor, "postprocess_det"):
    raise RuntimeError("postprocess_det not found!")

if not hasattr(predictor, "postprocess_seg"):
    raise RuntimeError("postprocess_seg not found!")


# ============================================================
# 8. CPU WALL-CLOCK TIMERS
# ============================================================

stage_times = defaultdict(list)


def synchronize():
    torch.cuda.synchronize()


def make_timed_method(stage_name, original_method):

    def timed_method(self, *args, **kwargs):

        synchronize()
        start = time.perf_counter()

        output = original_method(*args, **kwargs)

        synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        stage_times[stage_name].append(elapsed)

        return output

    return timed_method


# Save original methods
original_preprocess = predictor.preprocess
original_det = predictor.postprocess_det
original_seg = predictor.postprocess_seg

# Wrap original methods
predictor.preprocess = types.MethodType(
    make_timed_method("Preprocessing", original_preprocess),
    predictor
)

predictor.postprocess_det = types.MethodType(
    make_timed_method("Detection Postprocessing", original_det),
    predictor
)

predictor.postprocess_seg = types.MethodType(
    make_timed_method("Lane Postprocessing", original_seg),
    predictor
)


# ============================================================
# 9. WARMUP
# ============================================================

print("\nStarting warmup...")

for i in range(WARMUP):

    yolo.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONF,
        iou=IOU,
        device=DEVICE,
        half=True,
        verbose=False,
        save=False
    )

torch.cuda.synchronize()

# Remove warmup measurements
layer_events.clear()
stage_times.clear()

print("Warmup completed:", WARMUP)


# ============================================================
# 10. FULL PIPELINE BENCHMARK
# ============================================================

print("\nBenchmark started...")

predict_wall_times = []
lane_extraction_times = []
end_to_end_times = []

for i in range(ITERATIONS):

    # Start complete pipeline timer
    synchronize()
    total_start = time.perf_counter()

    # --------------------------------------------------------
    # Model prediction: preprocessing + inference + postprocess
    # --------------------------------------------------------

    pred_start = time.perf_counter()

    result = yolo.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONF,
        iou=IOU,
        device=DEVICE,
        half=True,
        verbose=False,
        save=False
    )

    synchronize()

    pred_end = time.perf_counter()

    predict_wall_times.append(
        (pred_end - pred_start) * 1000
    )

    # --------------------------------------------------------
    # Extract boxes and mask (same as LaneDet.__call__)
    # --------------------------------------------------------

    det = result[0][0]

    boxes = (
        det.boxes.data.cpu().numpy()
        if det.boxes is not None
        else np.zeros((0, 6))
    )

    mask = result[1][0].to(torch.uint8).cpu().numpy()

    if mask.shape != image.shape[:2]:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    # --------------------------------------------------------
    # Lane extraction
    # --------------------------------------------------------

    lane_start = time.perf_counter()

    lanes = extract_lanes(mask, step=10)

    lane_end = time.perf_counter()

    lane_extraction_times.append(
        (lane_end - lane_start) * 1000
    )

    # Complete pipeline end
    synchronize()

    total_end = time.perf_counter()

    end_to_end_times.append(
        (total_end - total_start) * 1000
    )

    if (i + 1) % 20 == 0:
        print(f"Completed: {i + 1}/{ITERATIONS}")


# ============================================================
# 11. GPU LAYER LATENCY
# ============================================================

torch.cuda.synchronize()

for handle in handles:
    handle.remove()


layer_times = {}

for index, recorded in layer_events.items():

    total = sum(
        start.elapsed_time(end)
        for start, end in recorded
    )

    layer_times[index] = total / ITERATIONS


group_times = {}

for name, indices in groups.items():

    group_times[name] = sum(
        layer_times.get(index, 0.0)
        for index in indices
    )


# ============================================================
# 12. REPORT HELPERS
# ============================================================

def average(values):
    return float(np.mean(values)) if values else 0.0


def print_row(name, value):
    print(f"{name:<40} {value:>10.3f} ms")


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n")
print("=" * 65)
print("          COMPLETE STAGE-WISE LATENCY REPORT")
print("=" * 65)

print("\n[ GPU MODEL STAGES ]")

for name, value in group_times.items():
    print_row(name, value)

gpu_total = sum(group_times.values())

print("-" * 65)
print_row("Total GPU Layer Time", gpu_total)


print("\n[ PREPROCESSING AND POSTPROCESSING ]")

for name in [
    "Preprocessing",
    "Detection Postprocessing",
    "Lane Postprocessing"
]:
    print_row(name, average(stage_times[name]))


print("\n[ CPU LANE EXTRACTION ]")

print_row(
    "Lane Extraction",
    average(lane_extraction_times)
)


print("\n[ COMPLETE PIPELINE ]")

predict_avg = average(predict_wall_times)
e2e_avg = average(end_to_end_times)

print_row("YOLO Predict Wall Time", predict_avg)
print_row("End-to-End (Predict + Lane Extraction)", e2e_avg)

fps = 1000 / e2e_avg if e2e_avg > 0 else 0

print("-" * 65)
print(f"{'End-to-End FPS':<40} {fps:>10.2f}")

print("=" * 65)

print("\nBenchmark configuration:")
print("Warmup iterations:", WARMUP)
print("Measured iterations:", ITERATIONS)
print("Input resolution:", image.shape[1], "x", image.shape[0])
print("Model image size:", IMAGE_SIZE)
print("Detection boxes:", len(boxes))
print("Extracted lane lines:", len(lanes))

print("\nBenchmark completed successfully.")
