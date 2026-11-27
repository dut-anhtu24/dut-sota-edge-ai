"""
Crawl & auto-label additional real-world MULTI-OBJECT tabletop images (2..8 objects)
across the 7 target classes (bottle, cup, phone, book, mouse, box, toy_car) at 320x240 (OV7670 QVGA),
and synthesize realistic OV7670 noisy variants (sensor noise, defocus/motion blur, WB cast, JPEG artifacts).

Outputs into datasets/cv_ext/:
- raw_ovm/*.jpg           : downloaded 320x240 candidate images
- images/ovm_clean_*.jpg  : curated multi-object 320x240 images
- images/ovm_noisy_*.jpg  : OV7670 sensor-noisy 320x240 variants (same split group as clean!)
- labels/ovm_*.txt        : YOLO labels
- vis_check/ovm_grid_*.jpg: visual inspection grids
- train_ext.txt / val_ext.txt / ovm_summary.json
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
OUT_DIR = REPO_DIR / "datasets" / "cv_ext"
RAW_OVM_DIR = OUT_DIR / "raw_ovm"
IMG_DIR = OUT_DIR / "images"
LBL_DIR = OUT_DIR / "labels"
VIS_DIR = OUT_DIR / "vis_check"

for d in [RAW_OVM_DIR, IMG_DIR, LBL_DIR, VIS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]

# Diverse multi-object queries covering combinations of the 7 classes + realistic/low-light/messy desk scenes
MULTI_QUERIES = [
    # Desk combinations (cup, bottle, book, phone, mouse)
    "coffee mug book smartphone on wooden desk",
    "water bottle coffee cup notebook on table",
    "smartphone computer mouse notebook on desk",
    "messy study desk books water bottle mug",
    "office desk flatlay notebook mug phone mouse",
    "wooden table coffee cup book phone",
    "student desk books bottle cup phone",
    "bedside table book phone water bottle",
    "cafe table coffee mug notebook smartphone",
    "work desk mouse notebook coffee cup",
    "bookshelf desk water bottle books",
    "plastic water bottle and mug on desk",
    "glass bottle and cup on wooden table",
    "open book coffee cup and phone on table",
    "stack of books mug and phone on desk",
    "wireless mouse smartphone and book on table",
    "gaming mouse notebook water bottle desk",
    "notebook pen coffee mug smartphone flatlay",
    # Boxes + mixed items
    "cardboard boxes and bottle on table",
    "small cardboard box book cup on desk",
    "cardboard shipping boxes on wooden table",
    "delivery boxes stacked on floor or table",
    "package box smartphone notebook on desk",
    "shoe box and books on table",
    "craft box and mug on wooden table",
    # Toy cars + mixed items
    "diecast toy cars on wooden table",
    "miniature toy cars and box on table",
    "toy car and book on wooden desk",
    "toy cars collection on desk shelf",
    "hot wheels cars on wooden table",
    "toy car coffee mug notebook on desk",
    "plastic toy car and cardboard box",
    "model cars parked on wooden table",
    # Low light / webcam / noisy / candid real photos
    "dim light messy desk mug book phone",
    "low light bedroom desk water bottle phone",
    "candid photo messy desk coffee cup books",
    "webcam view desk books mug mouse",
    "cluttered office table bottles cups papers",
    "night desk lamp book coffee mug phone",
    "real photo study table books bottle",
    "indoor table water bottles cups boxes",
    # Vietnamese queries for local/realistic tabletop contexts
    "ban lam viec coc nuoc sach dien thoai",
    "ban hoc sach vo chai nuoc dien thoai",
    "coc ca phe sach dien thoai tren ban go",
    "do choi xe hoi mo hinh tren ban",
    "thung carton hop giay tren ban",
]

COCO_TO_TARGET = {39: 0, 41: 1, 67: 2, 73: 3, 64: 4}
# Allow normal desk context (chair, dining table, potted plant, tv/monitor, laptop, keyboard)
COCO_BG_OK = {56, 58, 60, 62, 63, 66}
COCO_CLUTTER_FORBID = {0, 15, 16, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}
COCO_STREET_CONTEXT = {1, 3, 5, 7, 9, 10, 11, 12, 13}


def fetch_bing_async(q, first=1, count=45):
    hdr = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        r = requests.get(
            "https://www.bing.com/images/async",
            params={"q": q, "async": "content", "first": first, "count": count, "mkt": "en-US", "setlang": "en"},
            headers=hdr,
            timeout=9,
        )
        if r.status_code == 200:
            return re.findall(r'"murl":"(https?://[^"]+)"', html.unescape(r.text))
    except Exception:
        pass
    return []


def download_one(args):
    idx, url = args
    h = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
    out_p = RAW_OVM_DIR / f"ovm_raw_{idx:04d}_{h}.jpg"
    if out_p.exists() and out_p.stat().st_size > 2500:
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
                    nw = int(round(ih * ar))
                    x0 = (iw - nw) // 2
                    im = im[:, x0:x0 + nw]
                else:
                    nh = int(round(iw / ar))
                    y0 = (ih - nh) // 2
                    im = im[y0:y0 + nh, :]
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


def apply_ov7670_noise(im, rng):
    """Simulate realistic OV7670 320x240 camera degradation (non-geometric so bboxes stay exact)."""
    out = im.astype(np.float32)

    # 1. White-balance / tint shift (warm incandescent or cool fluorescent cast)
    gains = np.array([
        rng.uniform(0.84, 1.16),  # B
        rng.uniform(0.90, 1.10),  # G
        rng.uniform(0.84, 1.18),  # R
    ], dtype=np.float32)
    out *= gains

    # 2. Exposure + gamma shift (low-light or slight overexposure)
    alpha = rng.uniform(0.68, 1.22)
    beta = rng.uniform(-16.0, 14.0)
    out = np.clip(out * alpha + beta, 0.0, 255.0)
    gamma = rng.uniform(0.82, 1.35)
    out = 255.0 * np.power(out / 255.0, gamma)

    # 3. Slight optical defocus or motion blur
    blur_mode = rng.choice(["none", "gauss3", "motion3", "motion5"])
    if blur_mode == "gauss3":
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.4, 0.9))
    elif blur_mode == "motion3":
        k = np.zeros((3, 3), dtype=np.float32)
        if rng.random() < 0.5:
            k[1, :] = 1.0 / 3.0
        else:
            k[:, 1] = 1.0 / 3.0
        out = cv2.filter2D(out, -1, k)
    elif blur_mode == "motion5":
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 1:4] = 1.0 / 3.0
        out = cv2.filter2D(out, -1, k)

    # 4. Sensor read noise + shot noise + chroma speckle
    sigma_luma = rng.uniform(5.5, 14.5)
    luma_noise = rng.normal(0.0, sigma_luma, size=(240, 320, 1)).astype(np.float32)
    chroma_noise = rng.normal(0.0, rng.uniform(2.5, 7.5), size=(240, 320, 3)).astype(np.float32)
    out = np.clip(out + luma_noise + chroma_noise, 0.0, 255.0).astype(np.uint8)

    # 5. JPEG compression artifacts typical of ESP32 QVGA stream
    q = int(rng.randint(46, 74))
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            return dec
    return out


def main():
    # Gather URLs from Bing across 2 pages per query
    urls, seen_urls = [], set()
    for q in MULTI_QUERIES:
        for first in (1, 46):
            found = fetch_bing_async(q, first=first, count=45)
            added = 0
            for u in found:
                if u not in seen_urls:
                    seen_urls.add(u)
                    urls.append(u)
                    added += 1
            if first == 1:
                print(f"Query '{q}': +{added} URLs (total={len(urls)})", flush=True)
            time.sleep(0.08)

    print(f"Downloading {len(urls)} candidate 320x240 URLs...", flush=True)
    with ThreadPoolExecutor(max_workers=20) as ex:
        list(ex.map(download_one, enumerate(urls)))

    raw_paths = (
        sorted(RAW_OVM_DIR.glob("ovm_raw_*.jpg"))
        + sorted((OUT_DIR / "raw_multi").glob("*.jpg"))
        + sorted((OUT_DIR / "raw").glob("*.jpg"))
    )
    print(f"Downloaded/cached 320x240 candidates (all raw dirs): {len(raw_paths)}", flush=True)

    # Remove any previous ovm_* outputs cleanly and hash existing non-ovm images to prevent duplicates
    seen_hashes = set()
    for ep in list(IMG_DIR.glob("*.jpg")):
        if ep.name.startswith("ovm_"):
            ep.unlink()
            lp0 = LBL_DIR / f"{ep.stem}.txt"
            if lp0.exists():
                lp0.unlink()
        else:
            im0 = cv2.imdecode(np.fromfile(ep.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im0 is not None:
                seen_hashes.add(dhash(im0))
    for vp in VIS_DIR.glob("ovm_grid_*.jpg"):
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

    np_rng = np.random.RandomState(20261127)
    py_rng = random.Random(20261127)

    kept_groups = []  # list of (group_id, clean_path, noisy_path, final_boxes)
    cls_counter_clean = Counter()
    cls_counter_total = Counter()

    for p in raw_paths:
        im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (240, 320):
            continue
        dh = dhash(im)
        if dh in seen_hashes:
            continue

        # Reject white-background studio cutouts / cartoons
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
                    if sf >= 0.34:
                        coco_valid.append((COCO_TO_TARGET[ci], sf, [x1, y1, x2, y2]))
                    continue
                if ci in (2, 7) and sf >= 0.32:
                    coco_cars.append((6, sf, [x1, y1, x2, y2]))
                    continue
                if ci in COCO_STREET_CONTEXT and sf >= 0.38 and area >= 0.05:
                    street_hits += 1
                if ci in COCO_CLUTTER_FORBID and sf >= 0.32 and area >= 0.05:
                    clutter_area += area
                elif ci not in COCO_TO_TARGET and ci not in COCO_BG_OK and sf >= 0.42 and area >= 0.08:
                    clutter_area += area

        if clutter_area > 0.22 or street_hits > 0:
            continue

        world_low, world_valid = [], []
        if r_world.boxes is not None and len(r_world.boxes):
            for c, s, b in zip(r_world.boxes.cls, r_world.boxes.conf, r_world.boxes.xyxyn):
                ci, sf = int(c), float(s)
                box = b.tolist()
                world_low.append((ci, sf, box))
                if sf >= 0.28:
                    world_valid.append((ci, sf, box))

        final_boxes = []
        for ci, sf, box in coco_valid:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if 0.004 <= area <= 0.85:
                if sf >= 0.38 or any(wc == ci and iou_box(box, wb) >= 0.32 for wc, _, wb in world_valid):
                    final_boxes.append((ci, sf, box))

        for _, sf, box in coco_cars:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if 0.008 <= area <= 0.80 and any(wc == 6 and ws >= 0.28 and iou_box(box, wb) >= 0.30 for wc, ws, wb in world_valid):
                final_boxes.append((6, sf, box))

        for wc, ws, wb in world_valid:
            area = (wb[2] - wb[0]) * (wb[3] - wb[1])
            if area < 0.006 or area > 0.82:
                continue
            min_w_conf = 0.34 if wc in (5, 6) else 0.40
            if ws < min_w_conf:
                continue
            if not any(iou_box(wb, fb) >= 0.30 for _, _, fb in final_boxes):
                final_boxes.append((wc, ws, wb))

        # Keep true MULTI-OBJECT scenes (2..8 objects)
        if not (2 <= len(final_boxes) <= 8):
            continue

        unlabeled_extra = 0
        for rc, rs, rb in raw_target_boxes + world_low:
            if rs >= 0.26 and not any(iou_box(rb, fb) >= 0.25 for _, _, fb in final_boxes):
                unlabeled_extra += 1
        if unlabeled_extra >= 4:
            continue

        seen_hashes.add(dh)
        gid = f"{len(kept_groups):04d}_{dh[:8]}"
        clean_name = f"ovm_clean_{gid}.jpg"
        noisy1_name = f"ovm_noisy1_{gid}.jpg"
        noisy2_name = f"ovm_noisy2_{gid}.jpg"

        clean_dst = IMG_DIR / clean_name
        noisy1_dst = IMG_DIR / noisy1_name
        noisy2_dst = IMG_DIR / noisy2_name
        clean_dst.write_bytes(p.read_bytes())

        noisy1_im = apply_ov7670_noise(im, np_rng)
        noisy2_im = apply_ov7670_noise(im, np_rng)
        cv2.imwrite(noisy1_dst.as_posix(), noisy1_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        cv2.imwrite(noisy2_dst.as_posix(), noisy2_im, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        lbl_lines = []
        for fc, fs, (x1, y1, x2, y2) in final_boxes:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = (x2 - x1), (y2 - y1)
            lbl_lines.append(f"{fc} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            cls_counter_clean[fc] += 1
            cls_counter_total[fc] += 3

        lbl_text = "\n".join(lbl_lines)
        (LBL_DIR / f"{Path(clean_name).stem}.txt").write_text(lbl_text, encoding="utf-8")
        (LBL_DIR / f"{Path(noisy1_name).stem}.txt").write_text(lbl_text, encoding="utf-8")
        (LBL_DIR / f"{Path(noisy2_name).stem}.txt").write_text(lbl_text, encoding="utf-8")
        kept_groups.append((gid, clean_dst, noisy1_dst, noisy2_dst, final_boxes))

    # Build visual check pages (showing clean & noisy1 pairs with boxes)
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 255, 255)]
    vis_items = []
    for _, cp, np1_p, _, bxs in kept_groups:
        vis_items.append((cp, bxs))
        vis_items.append((np1_p, bxs))

    for page in range((len(vis_items) + 19) // 20):
        chunk = vis_items[page * 20:(page + 1) * 20]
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
            cv2.putText(im, f"{img_p.name[:18]} ({len(bxs)})", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            canvas[r_idx * 240:(r_idx + 1) * 240, c_idx * 320:(c_idx + 1) * 320] = im
        cv2.imwrite((VIS_DIR / f"ovm_grid_{page}.jpg").as_posix(), canvas)

    # Group-level train/val split so clean & noisy of same scene NEVER leak across train/val
    gids = [g[0] for g in kept_groups]
    py_rng.shuffle(gids)
    n_val_g = max(1, int(round(len(gids) * 0.25))) if len(gids) >= 4 else 0
    val_gids = set(gids[:n_val_g])

    ovm_train, ovm_val = [], []
    for gid, cp, np1_p, np2_p, _ in kept_groups:
        if gid in val_gids:
            ovm_val.extend([cp.name, np1_p.name, np2_p.name])
        else:
            ovm_train.extend([cp.name, np1_p.name, np2_p.name])

    prev_train = [x.strip() for x in (OUT_DIR / "train_ext.txt").read_text(encoding="utf-8").splitlines()
                  if x.strip() and not x.strip().startswith("ovm_")]
    prev_val = [x.strip() for x in (OUT_DIR / "val_ext.txt").read_text(encoding="utf-8").splitlines()
                if x.strip() and not x.strip().startswith("ovm_")]

    (OUT_DIR / "train_ext.txt").write_text("\n".join(sorted(prev_train + ovm_train)), encoding="utf-8")
    (OUT_DIR / "val_ext.txt").write_text("\n".join(sorted(prev_val + ovm_val)), encoding="utf-8")

    # Also generate 300 OV7670-noisy 320x240 multi-object scenes from BTC train (>=3 objects) with exact GT labels
    btc_ov_dir = REPO_DIR / "datasets" / "ov7670_btc_noisy"
    (btc_ov_dir / "images").mkdir(parents=True, exist_ok=True)
    (btc_ov_dir / "labels").mkdir(parents=True, exist_ok=True)
    btc_lbls = sorted((REPO_DIR / "datasets" / "btc" / "train" / "labels").glob("*.txt"))
    multi_btc = []
    for lp in btc_lbls:
        lines = [x.strip() for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(lines) >= 3:
            multi_btc.append((lp, lines))
    py_rng.shuffle(multi_btc)
    btc_sel = multi_btc[:300]
    btc_cls_cnt = Counter()
    for lp, lines in btc_sel:
        ip = REPO_DIR / "datasets" / "btc" / "train" / "images" / f"{lp.stem}.jpg"
        if not ip.exists():
            ip = REPO_DIR / "datasets" / "btc" / "train" / "images" / f"{lp.stem}.png"
        if not ip.exists():
            continue
        im_b = cv2.imdecode(np.fromfile(ip.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im_b is None:
            continue
        if im_b.shape[:2] != (240, 320):
            im_b = cv2.resize(im_b, (320, 240), interpolation=cv2.INTER_AREA)
        noisy_b = apply_ov7670_noise(im_b, np_rng)
        cv2.imwrite((btc_ov_dir / "images" / f"{lp.stem}_ov7670.jpg").as_posix(), noisy_b, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        (btc_ov_dir / "labels" / f"{lp.stem}_ov7670.txt").write_text("\n".join(lines), encoding="utf-8")
        for ln in lines:
            btc_cls_cnt[int(ln.split()[0])] += 1

    summary = {
        "raw_candidates_320x240": len(raw_paths),
        "kept_multi_scenes": len(kept_groups),
        "new_images_added_clean_plus_noisy": len(kept_groups) * 3,
        "ovm_train_images": len(ovm_train),
        "ovm_val_images": len(ovm_val),
        "total_train_ext": len(prev_train) + len(ovm_train),
        "total_val_ext": len(prev_val) + len(ovm_val),
        "clean_class_counts": {TARGET_CLASSES[k]: v for k, v in sorted(cls_counter_clean.items())},
        "total_class_counts_with_noisy": {TARGET_CLASSES[k]: v for k, v in sorted(cls_counter_total.items())},
        "btc_ov7670_noisy_multi_scenes": len(btc_sel),
        "btc_ov7670_class_counts": {TARGET_CLASSES[k]: v for k, v in sorted(btc_cls_cnt.items())},
        "vis_pages": (len(vis_items) + 19) // 20,
    }
    (OUT_DIR / "ovm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OV7670 MULTI-OBJECT SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
