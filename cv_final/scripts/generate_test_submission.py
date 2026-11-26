"""
Run pure TFLite INT8 (`det_model_int8.tflite`) inference on all 4,000 Vòng sơ loại test images
and generate drop-in submission CSVs matching Vòng sơ loại format (`detection_predictions` & `submission`).
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import csv
import json
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from train_yolo_micro import ART_DIR, BTC_DATA, decode_grid_numpy, IMG_W, IMG_H, CLASSES

TEST_IMG_DIR = BTC_DATA / "test" / "images"
ORIG_SUB_CSV = Path(r"D:\CODE\EDGE AI CHALLENGE\Vòng sơ loại\outputs\submission.csv")
OUT_DET_CSV = ART_DIR / "detection_predictions_int8.csv"
OUT_SUB_CSV = Path(r"D:\CODE\EDGE AI CHALLENGE\Vòng sơ loại\outputs\submission_yolo_micro_int8.csv")


def main():
    t0 = time.time()
    tflite_bytes = (ART_DIR / "det_model_int8.tflite").read_bytes()
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    assert in_det["dtype"] == np.int8 and out_det["dtype"] == np.int8

    img_paths = sorted(TEST_IMG_DIR.glob("*"))
    print(f"Running pure TFLite INT8 inference on {len(img_paths)} test images...", flush=True)

    det_rows = []
    cls_counts = Counter()
    total_boxes_032 = 0

    for idx, p in enumerate(img_paths, 1):
        im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im.shape[1] != IMG_W or im.shape[0] != IMG_H:
            im = cv2.resize(im, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        rgb01 = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        q_in = np.clip(np.round(rgb01[None] / in_scale + in_zp), -128, 127).astype(np.int8)

        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        q_out = interp.get_tensor(out_det["index"])[0]
        f_out = (q_out.astype(np.float32) - out_zp) * out_scale

        # Use conf_thresh=0.02 for full PR-curve mAP evaluation (matching Vòng sơ loại format), top 30 boxes
        dets = decode_grid_numpy(f_out, conf_thresh=0.02, nms_iou=0.50, max_dets=30)
        preds_json = []
        for cls_id, sc, cx, cy, bw, bh in dets:
            x1 = round(max(0.0, min(float(IMG_W), (cx - bw * 0.5) * IMG_W)), 2)
            y1 = round(max(0.0, min(float(IMG_H), (cy - bh * 0.5) * IMG_H)), 2)
            x2 = round(max(0.0, min(float(IMG_W), (cx + bw * 0.5) * IMG_W)), 2)
            y2 = round(max(0.0, min(float(IMG_H), (cy + bh * 0.5) * IMG_H)), 2)
            preds_json.append({"class_id": int(cls_id), "score": round(float(sc), 4), "bbox": [x1, y1, x2, y2]})
            if sc >= 0.32:
                cls_counts[cls_id] += 1
                total_boxes_032 += 1

        det_rows.append({
            "task_type": "DETECTION",
            "sample_id": p.stem,
            "prediction": json.dumps(preds_json, separators=(",", ":")),
        })
        if idx % 1000 == 0:
            print(f"  Processed {idx}/{len(img_paths)} [{time.time()-t0:.1f}s]", flush=True)

    df_det = pd.DataFrame(det_rows)
    df_det.to_csv(OUT_DET_CSV, index=False)

    # Combine with original 4,000 INTENT rows from Vòng sơ loại submission.csv
    df_orig = pd.read_csv(ORIG_SUB_CSV)
    df_intent = df_orig[df_orig["task_type"] == "INTENT"].copy()
    df_sub = pd.concat([df_det, df_intent], ignore_index=True)
    df_sub.to_csv(OUT_SUB_CSV, index=False)

    dt = time.time() - t0
    print(f"\n[DONE in {dt:.1f}s]", flush=True)
    print(f"  Detection CSV : {OUT_DET_CSV} ({len(df_det)} rows)", flush=True)
    print(f"  Submission CSV: {OUT_SUB_CSV} ({len(df_sub)} rows: {df_sub['task_type'].value_counts().to_dict()})", flush=True)
    print(f"  Boxes @ score>=0.32: {total_boxes_032} -> { {CLASSES[k]: v for k, v in sorted(cls_counts.items())} }", flush=True)


if __name__ == "__main__":
    main()
