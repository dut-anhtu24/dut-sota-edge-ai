"""
Tune per-class confidence thresholds on the validation set for YOLOMicroESP32 INT8.
Runs the exact TFLite INT8 model or PyTorch QAT fused model across all validation images,
caches detections, and optimizes F1 / F2 / Precision-Recall tradeoffs per class.
"""
import os
import json
import time
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
import torch

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
BTC_DATA = REPO_DIR / "datasets" / "btc"
BTC_SPLITS = REPO_DIR.parent / "Vòng sơ loại" / "splits"
VAL_SPLIT_FILE = BTC_SPLITS / "val.txt"
TFLITE_PATH = REPO_DIR / "cv_final" / "artifacts" / "det_model_int8.tflite"
QAT_PT_PATH = REPO_DIR / "cv_final" / "artifacts" / "qat_fused_best.pt"

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
NUM_CLASSES = len(CLASSES)
IMG_W, IMG_H = 320, 240
GRID_W, GRID_H = 40, 30


def box_iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def box_iou_xyxy(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def decode_grid_numpy(out_hwc, min_conf=0.05):
    """Matches main/logic.c decode_grid_thresh cand extraction."""
    # out_hwc shape: [30, 40, 12]
    # v[0]: obj_logit, v[1]: tx, v[2]: ty, v[3]: bw, v[4]: bh, v[5..11]: class logits
    obj = 1.0 / (1.0 + np.exp(-np.clip(out_hwc[..., 0], -30.0, 30.0)))
    cls_logits = out_hwc[..., 5:5 + NUM_CLASSES]
    cls_sig = 1.0 / (1.0 + np.exp(-np.clip(cls_logits, -30.0, 30.0)))
    best_cls = np.argmax(cls_logits, axis=-1)
    
    # score = sig(v[0]) * sig(v[5 + best])
    # Take max over classes
    best_cls_sig = np.take_along_axis(cls_sig, best_cls[..., None], axis=-1)[..., 0]
    scores = obj * best_cls_sig
    
    mask = scores >= min_conf
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return []
    
    tx = out_hwc[ys, xs, 1]
    ty = out_hwc[ys, xs, 2]
    w = np.clip(out_hwc[ys, xs, 3], 0.02, 1.0)
    h = np.clip(out_hwc[ys, xs, 4], 0.02, 1.0)
    
    cx = (xs + tx) / GRID_W
    cy = (ys + ty) / GRID_H
    sc = scores[ys, xs]
    cl = best_cls[ys, xs]
    
    cands = []
    for i in range(len(ys)):
        x1 = np.clip(cx[i] - w[i] / 2.0, 0.0, 1.0)
        y1 = np.clip(cy[i] - h[i] / 2.0, 0.0, 1.0)
        x2 = np.clip(cx[i] + w[i] / 2.0, 0.0, 1.0)
        y2 = np.clip(cy[i] + h[i] / 2.0, 0.0, 1.0)
        cands.append({
            "cls": int(cl[i]),
            "score": float(sc[i]),
            "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "bbox_xywh": [float(cx[i]), float(cy[i]), float(w[i]), float(h[i])]
        })
    return cands


def apply_nms(cands, class_th, same_class_iou=0.50, cross_class_iou=0.40, max_dets=16):
    """Matches logic.c decode_grid_thresh exact NMS algorithm."""
    filtered = [c for c in cands if c["score"] >= class_th[c["cls"]]]
    filtered.sort(key=lambda x: -x["score"])
    
    keep = []
    for cand in filtered:
        if len(keep) >= max_dets:
            break
        ok = True
        for k in keep:
            iou_limit = same_class_iou if k["cls"] == cand["cls"] else cross_class_iou
            if box_iou_xyxy(k["bbox_xyxy"], cand["bbox_xyxy"]) > iou_limit:
                ok = False
                break
        if ok:
            keep.append(cand)
    return keep


def run_inference_all():
    print(f"Loading validation images from: {VAL_SPLIT_FILE}")
    lines = [x.strip() for x in VAL_SPLIT_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
    print(f"Found {len(lines)} validation images.")
    
    # Try loading TFLite interpreter
    import tensorflow as tf
    print(f"Loading INT8 TFLite model: {TFLITE_PATH}")
    interp = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    print(f"TFLite input: {in_det['shape']} {in_det['dtype']} (scale={in_scale}, zp={in_zp})")
    print(f"TFLite output: {out_det['shape']} {out_det['dtype']} (scale={out_scale}, zp={out_zp})")
    
    all_raw_cands = []
    all_gts = []
    valid_samples = 0
    t0 = time.time()
    
    for idx, line in enumerate(lines):
        stem = Path(line).stem
        img_path = BTC_DATA / "train" / "images" / f"{stem}.png"
        lbl_path = BTC_DATA / "train" / "labels" / f"{stem}.txt"
        
        if not img_path.exists():
            img_path = BTC_DATA / "train" / "images" / f"{stem}.jpg"
        if not img_path.exists():
            continue
            
        # Read GT boxes [cls, cx, cy, w, h]
        gts = []
        if lbl_path.exists():
            for l in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = l.strip().split()
                if len(parts) >= 5:
                    c = int(parts[0])
                    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    gts.append({
                        "cls": c,
                        "bbox_xywh": [cx, cy, w, h],
                        "bbox_xyxy": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
                    })
        all_gts.append(gts)
        
        # Read image RGB
        im = cv2.imread(str(img_path))
        if im is None:
            all_raw_cands.append([])
            continue
        im = cv2.resize(im, (IMG_W, IMG_H))
        im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        
        # Quantize to INT8
        arr_rgb01 = im_rgb.astype(np.float32) / 255.0
        q_in = np.clip(np.round(arr_rgb01 / in_scale + in_zp), -128, 127).astype(np.int8)
        q_in = np.expand_dims(q_in, 0)
        
        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        q_out = interp.get_tensor(out_det["index"])[0]
        f_out = (q_out.astype(np.float32) - out_zp) * out_scale
        
        cands = decode_grid_numpy(f_out, min_conf=0.05)
        all_raw_cands.append(cands)
        valid_samples += 1
        
        if (idx + 1) % 200 == 0 or (idx + 1) == len(lines):
            dt = time.time() - t0
            fps = (idx + 1) / dt
            print(f"Processed [{idx + 1}/{len(lines)}] images ({fps:.1f} img/s)...")
            
    return all_raw_cands, all_gts


def evaluate_threshold_vector(all_raw_cands, all_gts, class_th, iou_thresh=0.50):
    """Evaluates the entire dataset using the specific per-class threshold vector."""
    cls_tp = defaultdict(int)
    cls_fp = defaultdict(int)
    cls_fn = defaultdict(int)
    cls_gt = defaultdict(int)
    
    for cands, gts in zip(all_raw_cands, all_gts):
        for g in gts:
            cls_gt[g["cls"]] += 1
            
        preds = apply_nms(cands, class_th=class_th)
        
        for c in range(NUM_CLASSES):
            c_gts = [g for g in gts if g["cls"] == c]
            c_preds = [p for p in preds if p["cls"] == c]
            
            matched_gt = set()
            for p in c_preds:
                best_iou, best_gi = 0.0, -1
                for gi, g in enumerate(c_gts):
                    if gi in matched_gt:
                        continue
                    iou = box_iou_xyxy(p["bbox_xyxy"], g["bbox_xyxy"])
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_iou >= iou_thresh and best_gi >= 0:
                    matched_gt.add(best_gi)
                    cls_tp[c] += 1
                else:
                    cls_fp[c] += 1
            cls_fn[c] += len(c_gts) - len(matched_gt)
            
    stats = {}
    for c in range(NUM_CLASSES):
        tp = cls_tp[c]
        fp = cls_fp[c]
        fn = cls_fn[c]
        gt = cls_gt[c]
        p = tp / max(1, tp + fp)
        r = tp / max(1, gt)
        f1 = (2 * p * r) / max(1e-9, p + r)
        f2 = (5 * p * r) / max(1e-9, 4 * p + r)
        stats[c] = {
            "tp": tp, "fp": fp, "fn": fn, "gt": gt,
            "precision": p, "recall": r, "f1": f1, "f2": f2
        }
    return stats


def sweep_individual_classes(all_raw_cands, all_gts):
    """Grid sweep per class across thresholds [0.10, 0.60]."""
    thresh_candidates = np.arange(0.10, 0.625, 0.025)
    best_f1_th = {}
    best_f2_th = {}
    sweep_results = defaultdict(dict)
    
    print("\n--- Sweeping per-class thresholds [0.10 -> 0.60] ---")
    for c in range(NUM_CLASSES):
        c_name = CLASSES[c]
        best_f1, best_f1_val = 0.0, 0.30
        best_f2, best_f2_val = 0.0, 0.25
        
        for th in thresh_candidates:
            # Test isolated class threshold with others at 0.30
            th_vec = [0.30] * NUM_CLASSES
            th_vec[c] = float(th)
            
            # Simple direct eval for this class
            tp, fp, fn, total_gt = 0, 0, 0, 0
            for cands, gts in zip(all_raw_cands, all_gts):
                c_gts = [g for g in gts if g["cls"] == c]
                total_gt += len(c_gts)
                
                # NMS with current threshold
                preds = apply_nms(cands, class_th=th_vec)
                c_preds = [p for p in preds if p["cls"] == c]
                
                matched = set()
                for p in c_preds:
                    best_iou, best_gi = 0.0, -1
                    for gi, g in enumerate(c_gts):
                        if gi in matched:
                            continue
                        iou = box_iou_xyxy(p["bbox_xyxy"], g["bbox_xyxy"])
                        if iou > best_iou:
                            best_iou, best_gi = iou, gi
                    if best_iou >= 0.50 and best_gi >= 0:
                        matched.add(best_gi)
                        tp += 1
                    else:
                        fp += 1
                fn += len(c_gts) - len(matched)
                
            p = tp / max(1, tp + fp)
            r = tp / max(1, total_gt)
            f1 = (2 * p * r) / max(1e-9, p + r)
            f2 = (5 * p * r) / max(1e-9, 4 * p + r)
            
            sweep_results[c_name][f"{th:.3f}"] = {
                "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "F2": round(f2, 4),
                "TP": tp, "FP": fp, "FN": fn
            }
            
            if f1 > best_f1:
                best_f1 = f1
                best_f1_val = th
            if f2 > best_f2:
                best_f2 = f2
                best_f2_val = th
                
        best_f1_th[c_name] = (round(best_f1_val, 3), round(best_f1, 4))
        best_f2_th[c_name] = (round(best_f2_val, 3), round(best_f2, 4))
        print(f"Class {c_name:8s} -> Optimal F1 Thresh: {best_f1_val:.3f} (F1={best_f1:.4f}) | Optimal F2 Thresh: {best_f2_val:.3f} (F2={best_f2:.4f})")
        
    return best_f1_th, best_f2_th, sweep_results


def main():
    all_raw_cands, all_gts = run_inference_all()
    best_f1_th, best_f2_th, sweep_results = sweep_individual_classes(all_raw_cands, all_gts)
    
    # Compare Baseline vs Optimal F1 vs Optimal F2
    base_th = [0.30] * NUM_CLASSES
    f1_th = [best_f1_th[c][0] for c in CLASSES]
    f2_th = [best_f2_th[c][0] for c in CLASSES]
    
    base_stats = evaluate_threshold_vector(all_raw_cands, all_gts, base_th)
    opt_stats = evaluate_threshold_vector(all_raw_cands, all_gts, f1_th)
    f2_stats = evaluate_threshold_vector(all_raw_cands, all_gts, f2_th)
    
    summary = {
        "baseline_thresh_0_30": {
            CLASSES[c]: base_stats[c] for c in range(NUM_CLASSES)
        },
        "optimal_f1_thresholds": {
            CLASSES[c]: {
                "threshold": f1_th[c],
                **opt_stats[c]
            } for c in range(NUM_CLASSES)
        },
        "optimal_f2_thresholds": {
            CLASSES[c]: {
                "threshold": f2_th[c],
                **f2_stats[c]
            } for c in range(NUM_CLASSES)
        },
        "sweep_details": sweep_results
    }
    
    out_file = REPO_DIR / "cv_final" / "artifacts" / "threshold_optimization_report.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Threshold tuning report saved -> {out_file}")


if __name__ == "__main__":
    main()
