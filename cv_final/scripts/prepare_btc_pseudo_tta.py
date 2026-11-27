"""
Generate high-precision 4-view TTA WBF pseudo-labels for all 4,000 BTC test images
using Phase 1 (best_map50.pt) + Phase 2 (best_map50.pt) Teachers from Vong So Loai.
Keeps original 6,000 train and 4,000 test unmerged/intact on disk.
"""
import json
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from ultralytics import YOLO

TEST_IMG_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline\datasets\btc\test\images")
OUT_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline\datasets\cv_btc_tta")
LBL_DIR = OUT_DIR / "labels"
LBL_DIR.mkdir(parents=True, exist_ok=True)

P1_WEIGHTS = Path(r"D:\CODE\EDGE AI CHALLENGE\Vòng sơ loại\runs\train\yolov8n_micro_deep_local\weights\best_map50.pt")
P2_WEIGHTS = Path(r"D:\CODE\EDGE AI CHALLENGE\Vòng sơ loại\runs\train_phase2\yolov8n_micro_deep_self_trained\weights\best_map50.pt")


def iou_box(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def predict_view(model, img_paths, imgsz=480, hflip=False, batch=64):
    all_boxes = []
    for i in range(0, len(img_paths), batch):
        chunk = img_paths[i:i + batch]
        imgs = []
        for p in chunk:
            im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if hflip:
                im = cv2.flip(im, 1)
            imgs.append(im)
        res = model.predict(imgs, imgsz=imgsz, rect=True, conf=0.25, iou=0.55, batch=batch, verbose=False, device=0)
        for r in res:
            boxes = []
            if r.boxes is not None and len(r.boxes):
                for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn):
                    x1, y1, x2, y2 = b.tolist()
                    if hflip:
                        x1, x2 = 1.0 - x2, 1.0 - x1
                    boxes.append((int(c), float(s), [max(0.0, min(1.0, v)) for v in (x1, y1, x2, y2)]))
            all_boxes.append(boxes)
    return all_boxes


def wbf_views(views, iou_thr=0.55):
    all_b = []
    for vi, v in enumerate(views):
        for c, s, box in v:
            all_b.append((c, s, box, vi))
    all_b.sort(key=lambda x: -x[1])
    clusters = []
    for c, s, box, vi in all_b:
        matched, best_i = None, iou_thr
        for cl in clusters:
            if cl["c"] == c:
                v_i = iou_box(box, cl["avg_box"])
                if v_i >= best_i:
                    best_i, matched = v_i, cl
        if matched is None:
            clusters.append({"c": c, "items": [(s, box, vi)], "avg_box": box[:]})
        else:
            matched["items"].append((s, box, vi))
            tot_s = sum(it[0] for it in matched["items"])
            matched["avg_box"] = [sum(it[0] * it[1][k] for it in matched["items"]) / tot_s for k in range(4)]

    out = []
    n_total_views = len(views)
    for cl in clusters:
        best_per_view = {}
        for s, _, vi in cl["items"]:
            best_per_view[vi] = max(best_per_view.get(vi, 0.0), s)
        conf_wbf = sum(best_per_view.values()) / n_total_views
        out.append((cl["c"], conf_wbf, cl["avg_box"], len(best_per_view)))
    return out


def main():
    test_imgs = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg"}])
    print(f"Found {len(test_imgs)} BTC test images.")
    m1 = YOLO(P1_WEIGHTS.as_posix())
    m2 = YOLO(P2_WEIGHTS.as_posix())

    print("Running 4-view Teacher TTA (P1@480, P1-flip@480, P2@480, P2-flip@512)...")
    v0 = predict_view(m1, test_imgs, imgsz=480, hflip=False)
    v1 = predict_view(m1, test_imgs, imgsz=480, hflip=True)
    v2 = predict_view(m2, test_imgs, imgsz=480, hflip=False)
    v3 = predict_view(m2, test_imgs, imgsz=512, hflip=True)

    # Keep boxes with WBF score >= 0.45 and agreed upon by >= 2 views (~99% Precision, ~92% Recall)
    kept_imgs = []
    cls_counts = Counter()
    tot_boxes = 0
    for idx, p in enumerate(test_imgs):
        fused = wbf_views([v0[idx], v1[idx], v2[idx], v3[idx]])
        kept = [it for it in fused if it[1] >= 0.45 and it[3] >= 2]
        if not kept:
            continue
        lines = []
        for c, s, (x1, y1, x2, y2), nv in kept:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = (x2 - x1), (y2 - y1)
            if bw > 0.01 and bh > 0.01:
                lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {s:.4f}")
                cls_counts[c] += 1
                tot_boxes += 1
        if lines:
            (LBL_DIR / f"{p.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            kept_imgs.append(p.as_posix())

    (OUT_DIR / "test_tta_imgs.txt").write_text("\n".join(kept_imgs), encoding="utf-8")
    summary = {"total_test_imgs": len(test_imgs), "kept_imgs": len(kept_imgs), "total_boxes": tot_boxes, "cls_counts": dict(cls_counts)}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE BTC Test TTA Pseudo-Labels:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
