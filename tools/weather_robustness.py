"""
A-YOLOM-S synthetic-weather robustness and inference benchmark.

Run from repository root:
    python tools/weather_robustness.py --weights runs/multi/bdd_laptop/weights/best.pt --limit 100

This first version measures inference speed and records basic output diagnostics.
Accuracy metrics (mAP/IoU/Dice) will be added after annotation formats are verified.
"""

import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def apply_weather(image, condition, severity=1, seed=0):
    """Apply geometry-preserving synthetic weather/illumination effects."""
    rng = np.random.default_rng(seed)
    img = image.astype(np.float32)
    h, w = img.shape[:2]

    if condition == "normal":
        out = img

    elif condition == "low_light":
        factor = [0.65, 0.42, 0.25][severity - 1]
        out = img * factor
        out = np.power(np.clip(out / 255.0, 0, 1), 1.15) * 255

    elif condition == "bright":
        alpha = [1.15, 1.35, 1.60][severity - 1]
        beta = [12, 25, 40][severity - 1]
        out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta).astype(np.float32)

    elif condition == "shadow":
        out = img.copy()
        overlay = np.ones((h, w), dtype=np.float32)
        polygon = np.array([
            [int(w * 0.05), int(h * 0.05)],
            [int(w * 0.62), int(h * 0.02)],
            [int(w * 0.95), int(h * 0.92)],
            [int(w * 0.35), int(h * 0.98)],
        ], dtype=np.int32)
        cv2.fillPoly(overlay, [polygon], 0.55 - 0.12 * (severity - 1))
        out *= overlay[:, :, None]

    elif condition == "rain":
        out = img.copy()
        overlay = np.zeros_like(image)
        n_drops = [350, 750, 1300][severity - 1]
        length = [8, 14, 21][severity - 1]
        for _ in range(n_drops):
            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h))
            cv2.line(overlay, (x, y), (x - 3, min(h - 1, y + length)),
                     (190, 200, 210), 1, cv2.LINE_AA)
        out = cv2.addWeighted(np.clip(out, 0, 255).astype(np.uint8),
                              1.0, overlay, [0.18, 0.28, 0.38][severity - 1], 0)
        out = out.astype(np.float32)

    elif condition == "fog":
        fog = np.full_like(img, 225.0)
        alpha = [0.18, 0.32, 0.48][severity - 1]
        out = cv2.addWeighted(np.clip(img, 0, 255).astype(np.uint8), 1 - alpha,
                              fog.astype(np.uint8), alpha, 0).astype(np.float32)

    elif condition == "night":
        # Darken, add a subtle cool tint, and slightly reduce contrast.
        factor = [0.42, 0.28, 0.16][severity - 1]
        out = img * factor
        out[:, :, 0] *= 1.12  # B channel in OpenCV
        out[:, :, 2] *= 0.88  # R channel
        out = cv2.GaussianBlur(out, (3, 3), 0)

    else:
        raise ValueError(f"Unknown weather condition: {condition}")

    return np.clip(out, 0, 255).astype(np.uint8)


def cuda_sync(device):
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()


def get_image_files(folder):
    files = [p for p in Path(folder).rglob("*")
             if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def run_benchmark(args):
    repo = Path.cwd()
    image_dir = Path(args.images)
    if not image_dir.is_absolute():
        image_dir = repo / image_dir

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = repo / weights

    if not image_dir.exists():
        raise FileNotFoundError(f"Validation image folder not found: {image_dir}")
    if not weights.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")

    images = get_image_files(image_dir)
    if not images:
        raise RuntimeError(f"No images found in: {image_dir}")
    if args.limit > 0:
        images = images[:args.limit]

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = 0 if use_cuda else "cpu"
    print(f"Device: {'CUDA' if use_cuda else 'CPU'}")
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Images selected: {len(images)}")
    print(f"Checkpoint: {weights}")

    print("Loading custom multi-task model...")
    model = YOLO(str(weights), task="multi")

    conditions = [("normal", 1)]
    for name in ("low_light", "bright", "shadow", "rain", "fog", "night"):
        for severity in (1, 2, 3):
            conditions.append((name, severity))

    if args.conditions:
        requested = set(args.conditions.split(","))
        conditions = [x for x in conditions if x[0] in requested]
        if not conditions:
            raise ValueError("No valid conditions selected. Use names: normal,low_light,bright,shadow,rain,fog,night")

    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = repo / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    if args.save_images:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    # Warm-up with one real image. Warm-up time is not included in metrics.
    warmup = cv2.imread(str(images[0]))
    if warmup is not None:
        for _ in range(args.warmup):
            _ = model.predict(
                source=warmup, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                device=device, half=use_cuda, verbose=False, save=False
            )
        cuda_sync(device)

    total_runs = len(images) * len(conditions)
    run_no = 0

    for image_index, image_path in enumerate(images, start=1):
        original = cv2.imread(str(image_path))
        if original is None:
            print(f"[SKIP] Cannot read: {image_path}")
            continue

        for condition, severity in conditions:
            run_no += 1
            test_image = apply_weather(
                original, condition, severity,
                seed=args.seed + image_index * 100 + severity
            )

            cuda_sync(device)
            start = time.perf_counter()
            prediction = model.predict(
                source=test_image,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
                half=use_cuda,
                verbose=False,
                save=False,
            )
            cuda_sync(device)
            latency_ms = (time.perf_counter() - start) * 1000.0

            # Match the output structure used by this repository's run_lanedet.py.
            detection_count = -1
            lane_mask_shape = ""
            output_note = "prediction_returned"

            try:
                det = prediction[0][0]
                if getattr(det, "boxes", None) is not None:
                    detection_count = int(len(det.boxes))
                if len(prediction) > 1 and prediction[1] is not None:
                    mask_obj = prediction[1][0]
                    if hasattr(mask_obj, "shape"):
                        lane_mask_shape = "x".join(map(str, mask_obj.shape))
                    else:
                        lane_mask_shape = "available"
                else:
                    output_note = "no_second_output_found"
            except Exception as exc:
                output_note = f"output_parse_warning: {type(exc).__name__}"

            rows.append({
                "image": image_path.name,
                "condition": condition,
                "severity": severity,
                "latency_ms": round(latency_ms, 3),
                "fps_single_image": round(1000.0 / latency_ms, 3) if latency_ms > 0 else 0,
                "detection_count": detection_count,
                "lane_mask_shape": lane_mask_shape,
                "output_note": output_note,
            })

            if args.save_images and image_index <= args.preview_count:
                preview_name = f"{image_path.stem}_{condition}_s{severity}{image_path.suffix}"
                cv2.imwrite(str(preview_dir / preview_name), test_image)

            if run_no % 20 == 0 or run_no == total_runs:
                print(f"[{run_no}/{total_runs}] {image_path.name} | "
                      f"{condition} severity {severity} | {latency_ms:.2f} ms")

    per_image_csv = out_dir / "per_image_results.csv"
    with per_image_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for condition, severity in conditions:
        selected = [r["latency_ms"] for r in rows
                    if r["condition"] == condition and r["severity"] == severity]
        if not selected:
            continue
        arr = np.asarray(selected, dtype=np.float64)
        avg = float(np.mean(arr))
        summary.append({
            "condition": condition,
            "severity": severity,
            "images_tested": len(selected),
            "avg_latency_ms": round(avg, 3),
            "median_latency_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
            "avg_fps": round(1000.0 / avg, 3) if avg > 0 else 0,
            "min_latency_ms": round(float(np.min(arr)), 3),
            "max_latency_ms": round(float(np.max(arr)), 3),
        })

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\nBenchmark complete.")
    print(f"Per-image results: {per_image_csv}")
    print(f"Condition summary: {summary_csv}")
    print("\nCondition summary:")
    for item in summary:
        print(f"{item['condition']:10s} severity={item['severity']} | "
              f"avg={item['avg_latency_ms']:7.2f} ms | "
              f"P95={item['p95_latency_ms']:7.2f} ms | "
              f"FPS={item['avg_fps']:7.2f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Synthetic weather robustness and inference-speed benchmark for A-YOLOM-S"
    )
    parser.add_argument("--weights", default="runs/multi/bdd_laptop/weights/best.pt")
    parser.add_argument("--images", default="datasets_local/bdd_demo/images/val")
    parser.add_argument("--output", default="runs/weather_robustness")
    parser.add_argument("--limit", type=int, default=100,
                        help="Number of validation images; use 0 for all images")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="0",
                        help="GPU device (default 0) or cpu")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conditions", default="",
                        help="Optional comma-separated subset, e.g. normal,rain,fog")
    parser.add_argument("--save-images", action="store_true",
                        help="Save generated weather images for visual inspection")
    parser.add_argument("--preview-count", type=int, default=5,
                        help="Save weather previews for the first N source images")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
