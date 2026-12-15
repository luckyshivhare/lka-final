"""
Weather-wise detection + lane-segmentation accuracy evaluation for A-YOLOM-S.

Run from repository root:
  python tools/weather_accuracy.py --limit 20
  python tools/weather_accuracy.py --limit 100

Assumptions based on this repository's supplied label examples:
- detection labels: YOLO bbox format: class cx cy width height (normalized)
- lane labels: YOLO polygon format: class x1 y1 x2 y2 ... (normalized)
- lane class 17 -> model mask class 1 (solid), class 18 -> mask class 2 (dashed)
- model.predict output follows tools/run_lanedet.py:
    prediction[0][0].boxes.data = x1,y1,x2,y2,confidence,class
    prediction[1][0] = categorical lane mask
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from weather_robustness import apply_weather

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LANE_CLASS_MAP = {17: 1, 18: 2}


def read_detection_labels(path, width, height):
    targets = []
    if not path.exists():
        return targets
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, cx, cy, bw, bh = parts
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height
            targets.append([int(float(cls)), x1, y1, x2, y2])
    return targets


def read_lane_polygons(path, width, height):
    """Return integer class-map ground truth: 0 background, 1 solid, 2 dashed."""
    gt = np.zeros((height, width), dtype=np.uint8)
    if not path.exists():
        return gt
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            try:
                source_class = int(float(parts[0]))
                target_class = LANE_CLASS_MAP.get(source_class)
                coords = np.asarray(list(map(float, parts[1:])), dtype=np.float32)
            except ValueError:
                continue
            if target_class is None or len(coords) < 6 or len(coords) % 2:
                continue
            points = np.column_stack((coords[0::2] * width, coords[1::2] * height))
            points = np.round(points).astype(np.int32)
            cv2.fillPoly(gt, [points], int(target_class))
    return gt


def box_iou_one_to_many(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
    area1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / (area1 + area2 - inter + 1e-9)


def average_precision(recalls, precisions):
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    indices = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1]))


def detection_metrics(predictions, ground_truths, iou_threshold):
    """Compute class-aware AP and aggregate precision/recall at one IoU threshold."""
    class_ids = sorted({int(t[0]) for image_gts in ground_truths for t in image_gts} |
                       {int(p[5]) for image_preds in predictions for p in image_preds})
    aps, all_tp, all_fp, total_gt = [], 0, 0, 0

    for cls in class_ids:
        gt_by_image = {}
        cls_gt_count = 0
        for image_idx, gts in enumerate(ground_truths):
            cls_boxes = np.asarray([[g[1], g[2], g[3], g[4]] for g in gts if int(g[0]) == cls],
                                   dtype=np.float32).reshape(-1, 4)
            gt_by_image[image_idx] = {"boxes": cls_boxes, "matched": np.zeros(len(cls_boxes), dtype=bool)}
            cls_gt_count += len(cls_boxes)
        total_gt += cls_gt_count

        preds = []
        for image_idx, image_preds in enumerate(predictions):
            for p in image_preds:
                if int(p[5]) == cls:
                    preds.append((float(p[4]), image_idx, np.asarray(p[:4], dtype=np.float32)))
        preds.sort(key=lambda x: x[0], reverse=True)

        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        for j, (_, image_idx, pred_box) in enumerate(preds):
            gt_entry = gt_by_image[image_idx]
            gt_boxes = gt_entry["boxes"]
            if len(gt_boxes) == 0:
                fp[j] = 1
                continue
            ious = box_iou_one_to_many(pred_box, gt_boxes)
            best = int(np.argmax(ious))
            if ious[best] >= iou_threshold and not gt_entry["matched"][best]:
                tp[j] = 1
                gt_entry["matched"][best] = True
            else:
                fp[j] = 1

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / max(cls_gt_count, 1)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        if cls_gt_count > 0:
            aps.append(average_precision(recalls, precisions))
        all_tp += int(tp.sum())
        all_fp += int(fp.sum())

    precision = all_tp / max(all_tp + all_fp, 1)
    recall = all_tp / max(total_gt, 1)
    return {
        "precision50": precision,
        "recall50": recall,
        "map50": float(np.mean(aps)) if aps else 0.0,
        "classes_with_gt": len(aps),
    }


def lane_metrics(pred_mask, gt_mask):
    if pred_mask.shape != gt_mask.shape:
        pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
    ious, dices = [], []
    for cls in (1, 2):
        pred = pred_mask == cls
        gt = gt_mask == cls
        intersection = int(np.logical_and(pred, gt).sum())
        union = int(np.logical_or(pred, gt).sum())
        denom = int(pred.sum() + gt.sum())
        # If a class is absent from both GT and prediction, it is excluded.
        if union == 0:
            continue
        ious.append(intersection / union)
        dices.append((2 * intersection) / max(denom, 1))
    return {
        "lane_miou": float(np.mean(ious)) if ious else 0.0,
        "lane_dice": float(np.mean(dices)) if dices else 0.0,
    }


def parse_prediction(result):
    det = result[0][0]
    boxes = []
    if getattr(det, "boxes", None) is not None and det.boxes.data is not None:
        arr = det.boxes.data.detach().float().cpu().numpy()
        for row in arr:
            if len(row) >= 6:
                boxes.append([float(row[0]), float(row[1]), float(row[2]),
                              float(row[3]), float(row[4]), int(row[5])])

    if len(result) <= 1 or result[1] is None:
        raise RuntimeError("Model prediction did not return the lane-mask output (prediction[1]).")
    mask_tensor = result[1][0]
    if torch.is_tensor(mask_tensor):
        mask = mask_tensor.detach().cpu().numpy()
    else:
        mask = np.asarray(mask_tensor)
    mask = np.squeeze(mask)
    if mask.ndim != 2:
        raise RuntimeError(f"Expected 2D categorical lane mask, got shape {mask.shape}")
    return boxes, mask.astype(np.uint8)


def main(args):
    root = Path.cwd()
    images_dir = root / args.images
    det_labels_dir = root / args.detection_labels
    lane_labels_dir = root / args.lane_labels
    weights = root / args.weights
    for p in (images_dir, det_labels_dir, lane_labels_dir, weights):
        if not p.exists():
            raise FileNotFoundError(f"Required path not found: {p}")

    image_paths = sorted(p for p in images_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        image_paths = image_paths[:args.limit]
    if not image_paths:
        raise RuntimeError("No validation images found.")

    use_cuda = torch.cuda.is_available() and args.device.lower() != "cpu"
    device = 0 if use_cuda else "cpu"
    print(f"Device: {'CUDA' if use_cuda else 'CPU'}")
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Images: {len(image_paths)}")
    print("Loading model...")
    model = YOLO(str(weights), task="multi")

    conditions = [("normal", 1)]
    for name in ("low_light", "bright", "shadow", "rain", "fog", "night"):
        for severity in (1, 2, 3):
            conditions.append((name, severity))
    if args.conditions:
        wanted = set(args.conditions.split(","))
        conditions = [c for c in conditions if c[0] in wanted]

    output_dir = root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_rows, summary_rows = [], []

    # Warm up model and synchronize asynchronous CUDA work.
    sample = cv2.imread(str(image_paths[0]))
    for _ in range(args.warmup):
        model.predict(source=sample, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                      device=device, half=use_cuda, verbose=False, save=False)
    if use_cuda:
        torch.cuda.synchronize()

    for condition, severity in conditions:
        all_preds, all_gts = [], []
        lane_ious, lane_dices, latencies = [], [], []
        for idx, image_path in enumerate(image_paths, 1):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            h, w = image.shape[:2]
            det_gt_path = det_labels_dir / f"{image_path.stem}.txt"
            lane_gt_path = lane_labels_dir / f"{image_path.stem}.txt"
            gt_boxes = read_detection_labels(det_gt_path, w, h)
            gt_lane = read_lane_polygons(lane_gt_path, w, h)
            test_image = apply_weather(image, condition, severity,
                                       seed=args.seed + idx * 100 + severity)

            if use_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            prediction = model.predict(
                source=test_image, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                device=device, half=use_cuda, verbose=False, save=False
            )
            if use_cuda:
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) * 1000.0)

            pred_boxes, pred_lane = parse_prediction(prediction)
            pred_lane = cv2.resize(pred_lane, (w, h), interpolation=cv2.INTER_NEAREST)
            lane_score = lane_metrics(pred_lane, gt_lane)
            lane_ious.append(lane_score["lane_miou"])
            lane_dices.append(lane_score["lane_dice"])
            all_preds.append(pred_boxes)
            all_gts.append(gt_boxes)

            if idx % 20 == 0 or idx == len(image_paths):
                print(f"{condition} s{severity}: {idx}/{len(image_paths)}")

        det_score = detection_metrics(all_preds, all_gts, 0.5)
        arr = np.asarray(latencies, dtype=np.float64)
        summary_rows.append({
            "condition": condition,
            "severity": severity,
            "images_tested": len(latencies),
            "precision50": round(det_score["precision50"], 5),
            "recall50": round(det_score["recall50"], 5),
            "mAP50": round(det_score["map50"], 5),
            "lane_mIoU": round(float(np.mean(lane_ious)), 5) if lane_ious else 0,
            "lane_Dice": round(float(np.mean(lane_dices)), 5) if lane_dices else 0,
            "avg_latency_ms": round(float(np.mean(arr)), 3) if len(arr) else 0,
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 3) if len(arr) else 0,
            "avg_fps": round(1000.0 / float(np.mean(arr)), 3) if len(arr) and np.mean(arr) > 0 else 0,
        })
        print(f"RESULT {condition} s{severity}: "
              f"mAP50={det_score['map50']:.4f}, "
              f"lane mIoU={summary_rows[-1]['lane_mIoU']:.4f}, "
              f"lane Dice={summary_rows[-1]['lane_Dice']:.4f}")

    summary_path = output_dir / "accuracy_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nAccuracy evaluation complete.")
    print(f"Report: {summary_path}")
    print("Note: mAP50 uses class-aware greedy IoU matching; lane metrics use polygon-rasterized GT.")
    print("This script currently reports mAP50 (not mAP50-95).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/multi/bdd_laptop/weights/best.pt")
    parser.add_argument("--images", default="datasets_local/bdd_demo/images/val")
    parser.add_argument("--detection-labels", default="datasets_local/bdd_demo/detection-object/labels/val")
    parser.add_argument("--lane-labels", default="datasets_local/bdd_demo/seg-lane/labels/val")
    parser.add_argument("--output", default="runs/weather_robustness")
    parser.add_argument("--limit", type=int, default=20, help="0 = all validation images")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001,
                        help="Low confidence threshold is recommended for AP calculation.")
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conditions", default="")
    main(parser.parse_args())
