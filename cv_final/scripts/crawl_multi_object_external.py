"""
Crawl & auto-label real-world MULTI-OBJECT tabletop images (2..7 objects per image)
across the 7 target classes (bottle, cup, phone, book, mouse, box, toy_car)
via Bing Images async (`mkt=en-US`) + existing cached `raw/*.jpg` images.

Filters strictly via COCO YOLO11m + YOLOv8s-Worldv2 (rejecting clutter, people, food, piles,
and white-background cartoons), generates visual inspection sheets (`vis_check/multi_grid_*.jpg`),
and updates `train_ext.txt` / `val_ext.txt` without leaking or duplicating existing `data_ext` files.
"""
import re
import html
import json
import time
import hashlib
import random
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
from ultralytics import YOLO, YOLOWorld

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
OUT_DIR = REPO_DIR / "cv_final" / "data_ext"
RAW_DIR = OUT_DIR / "raw"
RAW_MULTI_DIR = OUT_DIR / "raw_multi"
IMG_DIR = OUT_DIR / "images"
LBL_DIR = OUT_DIR / "labels"
VIS_DIR = OUT_DIR / "vis_check"

for d in [RAW_MULTI_DIR, IMG_DIR, LBL_DIR, VIS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]

MULTI_QUERIES = [
    "coffee mug and book on wooden desk",
    "smartphone and notebook on desk",
    "water bottle and cup on table",
    "coffee cup smartphone notebook flatlay",
    "desk flatlay notebook mug phone",
    "water bottle notebook on wooden table",
    "cardboard boxes on wooden table",
    "multiple cardboard shipping boxes",
    "diecast toy cars on table",
    "toy cars collection wooden table",
    "computer mouse notebook desk",
    "bottles and mugs on table",
    "books and coffee cup on table",
    "minimalist desk mug notebook phone mouse",
]

COCO_TO_TARGET = {39: 0, 41: 1, 67: 2, 73: 3, 64: 4}
COCO_BG_OK = {56, 60}  # chair, dining table
COCO_CLUTTER_FORBID = {0, 15, 16, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 62, 63, 66}
COCO_STREET_CONTEXT = {1, 3, 5, 7, 9, 10, 11, 12, 13}


def fetch_bing_async(q, count=35):
    hdr = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        r = requests.get(
            "https://www.bing.com/images/async",
            params={"q": q, "async": "content", "first": 1, "count": count, "mkt": "en-US", "setlang": "en"},
            headers=hdr, timeout=9,
        )
        if r.status_code == 200:
            return re.findall(r'"murl":"(https?://[^"]+)"', html.unescape(r.text))
    except Exception:
        pass
    return []


def download_one(args):
    idx, url = args
    h = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
    out_p = RAW_MULTI_DIR / f"multi_b_{idx:03d}_{h}.jpg"
    if out_p.exists() and out_p.stat().st_size > 3000:
        return out_p
    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        r = requests.get(url, headers=hdr, timeout=7)
        if r.status_code == 200 and len(r.content) > 4000:
            im = cv2.imdecode(np.frombuffer(r.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is not None and min(im.shape[:2]) >= 140:
                ih, iw = im.shape[:2]
                ar = 4.0 / 3.0
                if iw / ih > ar:
                    nw = int(round(ih * ar)); x0 = (iw - nw) // 2; im = im[:, x0:x0 + nw]
                else:
                    nh = int(round(iw / ar)); y0 = (ih - nh) // 2; im = im[y0:y0 + nh, :]
                im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
                ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if ok:
                    out_p.write_bytes(enc.tobytes())
                    return out_p
    except Exception:
        pass
    return None


def iou_box(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def dhash(im):
    g = cv2.cvtColor(cv2.resize(im, (9, 8)), cv2.COLOR_BGR2GRAY)
    return hashlib.md5((g[:, 1:] > g[:, :-1]).tobytes()).hexdigest()[:12]


def main():
    urls, seen = [], set()
    for q in MULTI_QUERIES:
        found = fetch_bing_async(q, count=35)
        added = 0
        for u in found:
            if u not in seen:
                seen.add(u)
                urls.append(u)
                added += 1
        print(f"Query '{q}': {len(found)} URLs ({added} new)", flush=True)
        time.sleep(0.15)

    print(f"Downloading {len(urls)} candidate multi-object URLs...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(download_one, enumerate(urls)))

    raw_paths = sorted(RAW_MULTI_DIR.glob("multi_b_*.jpg")) + sorted(RAW_DIR.glob("*.jpg"))
    print(f"Total candidate 320x240 images to scan: {len(raw_paths)}", flush=True)

    seen_hashes = set()
    for ep in list(IMG_DIR.glob("*.jpg")):
        if ep.name.startswith("multi_"):
            ep.unlink()
            lp0 = LBL_DIR / f"{ep.stem}.txt"
            if lp0.exists():
                lp0.unlink()
        else:
            im0 = cv2.imdecode(np.fromfile(ep.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im0 is not None:
                seen_hashes.add(dhash(im0))
    for vp in VIS_DIR.glob("multi_grid_*.jpg"):
        vp.unlink()

    coco_model = YOLO("yolo11m.pt")
    world_model = YOLOWorld("yolov8s-worldv2.pt")
    world_model.set_classes([
        "water bottle",
        "cup or coffee mug",
        "smartphone or mobile phone",
        "book or notebook",
        "computer mouse",
        "cardboard box",
        "toy car",
    ])

    kept_multi = []
    cls_counter = Counter()

    for p in raw_paths:
        im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        dh = dhash(im)
        if dh in seen_hashes:
            continue

        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        white_frac = float(((im[:, :, 0] > 238) & (im[:, :, 1] > 238) & (im[:, :, 2] > 238)).mean())
        border = np.concatenate([im[0, :], im[-1, :], im[:, 0], im[:, -1]], axis=0)
        if (border.mean() > 246 and border.std() < 4.0) or (white_frac > 0.62 and hsv[:, :, 1].mean() < 22):
            continue

        r_coco = coco_model.predict(im, imgsz=480, conf=0.18, verbose=False, device=0)[0]
        r_world = world_model.predict(im, imgsz=480, conf=0.18, verbose=False, device=0)[0]

        clutter_area = 0.0
        street_hits = 0
        raw_target_boxes = []
        coco_valid = []
        coco_cars = []

        if r_coco.boxes is not None and len(r_coco.boxes):
            for c, s, b in zip(r_coco.boxes.cls, r_coco.boxes.conf, r_coco.boxes.xyxyn):
                ci, sf = int(c), float(s)
                x1, y1, x2, y2 = b.tolist()
                area = (x2 - x1) * (y2 - y1)
                if ci in COCO_TO_TARGET:
                    raw_target_boxes.append((COCO_TO_TARGET[ci], sf, [x1, y1, x2, y2]))
                    if sf >= 0.40:
                        coco_valid.append((COCO_TO_TARGET[ci], sf, [x1, y1, x2, y2]))
                    continue
                if ci in (2, 7) and sf >= 0.35:
                    coco_cars.append((6, sf, [x1, y1, x2, y2]))
                    continue
                if ci in COCO_STREET_CONTEXT and sf >= 0.38 and area >= 0.05:
                    street_hits += 1
                if ci in COCO_CLUTTER_FORBID and sf >= 0.30 and area >= 0.05:
                    clutter_area += area
                elif ci not in COCO_TO_TARGET and ci not in COCO_BG_OK and sf >= 0.38 and area >= 0.06:
                    clutter_area += area

        if clutter_area > 0.14 or street_hits > 0:
            continue

        world_low, world_valid = [], []
        if r_world.boxes is not None and len(r_world.boxes):
            for c, s, b in zip(r_world.boxes.cls, r_world.boxes.conf, r_world.boxes.xyxyn):
                ci, sf = int(c), float(s)
                box = b.tolist()
                world_low.append((ci, sf, box))
                if sf >= 0.32:
                    world_valid.append((ci, sf, box))

        final_boxes = []
        for ci, sf, box in coco_valid:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if 0.006 <= area <= 0.85:
                if sf >= 0.46 or any(wc == ci and iou_box(box, wb) >= 0.38 for wc, _, wb in world_valid):
                    final_boxes.append((ci, sf, box))

        for _, sf, box in coco_cars:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if 0.01 <= area <= 0.80 and any(wc == 6 and ws >= 0.35 and iou_box(box, wb) >= 0.35 for wc, ws, wb in world_valid):
                final_boxes.append((6, sf, box))

        for wc, ws, wb in world_valid:
            area = (wb[2] - wb[0]) * (wb[3] - wb[1])
            if area < 0.008 or area > 0.82:
                continue
            min_w_conf = 0.42 if wc in (5, 6) else 0.50
            if ws < min_w_conf:
                continue
            if not any(iou_box(wb, fb) >= 0.30 for _, _, fb in final_boxes):
                final_boxes.append((wc, ws, wb))

        # Keep true MULTI-OBJECT scenes (2..7 objects)
        if not (2 <= len(final_boxes) <= 7):
            continue

        unlabeled_extra = 0
        for rc, rs, rb in raw_target_boxes + world_low:
            if rs >= 0.24 and not any(iou_box(rb, fb) >= 0.25 for _, _, fb in final_boxes):
                unlabeled_extra += 1
        if unlabeled_extra >= 2:
            continue

        seen_hashes.add(dh)
        out_name = p.name if p.name.startswith("multi_") else f"multi_raw_{p.name}"
        dst = IMG_DIR / out_name
        dst.write_bytes(p.read_bytes())
        lbl_lines = []
        for fc, fs, (x1, y1, x2, y2) in final_boxes:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = (x2 - x1), (y2 - y1)
            lbl_lines.append(f"{fc} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            cls_counter[fc] += 1
        (LBL_DIR / f"{Path(out_name).stem}.txt").write_text("\n".join(lbl_lines), encoding="utf-8")
        kept_multi.append((dst, final_boxes))

    colors = [(0,0,255), (0,200,0), (255,0,0), (0,165,255), (255,0,255), (255,255,0), (0,255,255)]
    for page in range((len(kept_multi) + 19) // 20):
        chunk = kept_multi[page * 20:(page + 1) * 20]
        canvas = np.zeros((4 * 240, 5 * 320, 3), dtype=np.uint8)
        for k, (img_p, bxs) in enumerate(chunk):
            r_idx, c_idx = k // 5, k % 5
            im = cv2.imdecode(np.fromfile(img_p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
            for fc, fs, (x1, y1, x2, y2) in bxs:
                p1 = (int(x1 * 320), int(y1 * 240))
                p2 = (int(x2 * 320), int(y2 * 240))
                cv2.rectangle(im, p1, p2, colors[fc], 2)
                cv2.putText(im, f"{TARGET_CLASSES[fc]}:{fs:.2f}", (p1[0], max(14, p1[1] - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, colors[fc], 1, cv2.LINE_AA)
            cv2.putText(im, f"{img_p.name[:16]} ({len(bxs)})", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            canvas[r_idx * 240:(r_idx + 1) * 240, c_idx * 320:(c_idx + 1) * 320] = im
        cv2.imwrite((VIS_DIR / f"multi_grid_{page}.jpg").as_posix(), canvas)

    rng = random.Random(2026)
    multi_names = sorted([r[0].name for r in kept_multi])
    rng.shuffle(multi_names)
    n_val = max(1, int(round(len(multi_names) * 0.28))) if len(multi_names) >= 4 else 0
    multi_val = set(multi_names[:n_val])
    multi_train = set(multi_names[n_val:])

    prev_train = [x.strip() for x in (OUT_DIR / "train_ext.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.strip().startswith("multi_")]
    prev_val = [x.strip() for x in (OUT_DIR / "val_ext.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.strip().startswith("multi_")]

    (OUT_DIR / "train_ext.txt").write_text("\n".join(sorted(prev_train + list(multi_train))), encoding="utf-8")
    (OUT_DIR / "val_ext.txt").write_text("\n".join(sorted(prev_val + list(multi_val))), encoding="utf-8")

    summary = {
        "kept_multi_images": len(kept_multi),
        "multi_train": len(multi_train),
        "multi_val": len(multi_val),
        "total_train_ext": len(prev_train) + len(multi_train),
        "total_val_ext": len(prev_val) + len(multi_val),
        "multi_class_counts": {TARGET_CLASSES[k]: v for k, v in sorted(cls_counter.items())},
        "vis_pages": (len(kept_multi) + 19) // 20,
    }
    (OUT_DIR / "multi_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("MULTI-OBJECT CRAWL SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
