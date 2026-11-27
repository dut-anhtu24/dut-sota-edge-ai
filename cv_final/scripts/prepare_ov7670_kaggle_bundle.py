"""
Prepare real OV7670 photos (datasets/ov7670_tu_chup/data_chup.zip), auto-label them,
extract clean cutouts of `cup` & `toy_car` (+ `box`/`mouse`), composite them onto
the real OV7670 backgrounds at exact 320x240 + OV7670 JPEG quality, and assemble a
self-contained Kaggle dataset (`datasets/kaggle_cv_dataset/` + `datasets/kaggle_cv_dataset.zip`).
"""
import json
import shutil
import zipfile
import random
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO, YOLOWorld

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
ZIP_PATH = REPO_DIR / "datasets" / "ov7670_tu_chup" / "data_chup.zip"
REAL_DIR = REPO_DIR / "datasets" / "ov7670_tu_chup"
REAL_IMG_DIR = REAL_DIR / "images"
REAL_LBL_DIR = REAL_DIR / "labels"
REAL_VIS_DIR = REAL_DIR / "vis_check"
COMP_IMG_DIR = REAL_DIR / "composite_images"
COMP_LBL_DIR = REAL_DIR / "composite_labels"

KAGGLE_DIR = REPO_DIR / "datasets" / "kaggle_cv_dataset"
KAGGLE_ZIP = REPO_DIR / "datasets" / "kaggle_cv_dataset.zip"

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
COCO_TO_TARGET = {39: 0, 41: 1, 67: 2, 73: 3, 64: 4}
IMG_W, IMG_H = 320, 240


def iou_box(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def extract_76_real_photos():
    REAL_IMG_DIR.mkdir(parents=True, exist_ok=True)
    REAL_LBL_DIR.mkdir(parents=True, exist_ok=True)
    REAL_VIS_DIR.mkdir(parents=True, exist_ok=True)
    COMP_IMG_DIR.mkdir(parents=True, exist_ok=True)
    COMP_LBL_DIR.mkdir(parents=True, exist_ok=True)

    extracted = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for idx, name in enumerate(sorted(zf.namelist())):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            data = zf.read(name)
            im = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if im.shape[:2] != (IMG_H, IMG_W):
                im = cv2.resize(im, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            out_name = f"ov7670_real_{idx:03d}.jpg"
            out_p = REAL_IMG_DIR / out_name
            out_p.write_bytes(data)
            extracted.append(out_p)
    print(f"Extracted {len(extracted)} real OV7670 photos (320x240) to {REAL_IMG_DIR}", flush=True)
    return extracted


def auto_label_real_photos(real_paths, coco_model, world_model):
    cls_counts = Counter()
    real_boxes = {}  # stem -> list of (cls_id, conf, [x1,y1,x2,y2])

    for p in real_paths:
        im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        r_coco = coco_model.predict(im, imgsz=480, conf=0.22, verbose=False, device=0)[0]
        r_world = world_model.predict(im, imgsz=480, conf=0.22, verbose=False, device=0)[0]

        coco_valid, world_valid = [], []
        if r_coco.boxes is not None and len(r_coco.boxes):
            for c, s, b in zip(r_coco.boxes.cls, r_coco.boxes.conf, r_coco.boxes.xyxyn):
                ci, sf = int(c), float(s)
                box = b.tolist()
                if ci in COCO_TO_TARGET and sf >= 0.30:
                    coco_valid.append((COCO_TO_TARGET[ci], sf, box))
                elif ci in (2, 7) and sf >= 0.30:
                    coco_valid.append((6, sf, box))

        if r_world.boxes is not None and len(r_world.boxes):
            for c, s, b in zip(r_world.boxes.cls, r_world.boxes.conf, r_world.boxes.xyxyn):
                ci, sf = int(c), float(s)
                if sf >= 0.28:
                    world_valid.append((ci, sf, b.tolist()))

        final = []
        for ci, sf, box in coco_valid:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if 0.005 <= area <= 0.88:
                if sf >= 0.34 or any(wc == ci and iou_box(box, wb) >= 0.30 for wc, _, wb in world_valid):
                    final.append((ci, sf, box))

        for wc, ws, wb in world_valid:
            area = (wb[2] - wb[0]) * (wb[3] - wb[1])
            if 0.006 <= area <= 0.85 and ws >= (0.34 if wc in (5, 6) else 0.42):
                if not any(iou_box(wb, fb) >= 0.30 for _, _, fb in final):
                    final.append((wc, ws, wb))

        lbl_lines = []
        for fc, _, (x1, y1, x2, y2) in final:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = (x2 - x1), (y2 - y1)
            lbl_lines.append(f"{fc} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            cls_counts[CLASSES[fc]] += 1
        (REAL_LBL_DIR / f"{p.stem}.txt").write_text("\n".join(lbl_lines), encoding="utf-8")
        real_boxes[p.stem] = final

    # Render visual inspection grid for all 76 real photos
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 255, 255)]
    for page in range((len(real_paths) + 19) // 20):
        chunk = real_paths[page * 20:(page + 1) * 20]
        canvas = np.zeros((4 * IMG_H, 5 * IMG_W, 3), dtype=np.uint8)
        for k, p in enumerate(chunk):
            r_idx, c_idx = k // 5, k % 5
            im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
            for fc, fs, (x1, y1, x2, y2) in real_boxes[p.stem]:
                p1 = (int(x1 * IMG_W), int(y1 * IMG_H))
                p2 = (int(x2 * IMG_W), int(y2 * IMG_H))
                cv2.rectangle(im, p1, p2, colors[fc], 2)
                cv2.putText(im, f"{CLASSES[fc]}:{fs:.2f}", (p1[0], max(14, p1[1] - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, colors[fc], 1, cv2.LINE_AA)
            cv2.putText(im, f"{p.stem}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            canvas[r_idx * IMG_H:(r_idx + 1) * IMG_H, c_idx * IMG_W:(c_idx + 1) * IMG_W] = im
        cv2.imwrite((REAL_VIS_DIR / f"real_76_grid_{page}.jpg").as_posix(), canvas)

    print("Real 76 OV7670 auto-labeled class counts:", dict(cls_counts), flush=True)
    return real_boxes, cls_counts


def grabcut_cutout(im, x1, y1, x2, y2):
    """Extract soft alpha cutout from a bounding box using GrabCut + feathering."""
    h, w = im.shape[:2]
    pad_x, pad_y = max(4, int((x2 - x1) * 0.08)), max(4, int((y2 - y1) * 0.08))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = im[ry1:ry2, rx1:rx2]
    ch, cw = crop.shape[:2]
    if ch < 18 or cw < 18:
        return None, None
    rect = (max(1, x1 - rx1), max(1, y1 - ry1), max(4, min(cw - 2, x2 - x1)), max(4, min(ch - 2, y2 - y1)))
    mask = np.zeros((ch, cw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return None, None
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    fg_frac = float(fg.mean())
    if fg_frac < 0.12 or fg_frac > 0.94:
        return None, None
    # Smooth alpha edge
    fg = cv2.GaussianBlur(fg, (3, 3), 0.8)
    # Trim tightly to foreground bbox
    ys, xs = np.where(fg > 0.25)
    if len(xs) < 20 or len(ys) < 20:
        return None, None
    tx1, tx2 = int(xs.min()), int(xs.max()) + 1
    ty1, ty2 = int(ys.min()), int(ys.max()) + 1
    return crop[ty1:ty2, tx1:tx2], fg[ty1:ty2, tx1:tx2]


def harvest_cutouts(target_cls_ids=(1, 6), max_per_cls=35):
    """Harvest real cutouts of `cup` (1) and `toy_car` (6) from cv_ext and btc/train."""
    cutouts = {c: [] for c in target_cls_ids}

    sources = []
    ext_imgs = REPO_DIR / "datasets" / "cv_ext" / "images"
    ext_lbls = REPO_DIR / "datasets" / "cv_ext" / "labels"
    for p in sorted(ext_imgs.glob("*.jpg")):
        if "noisy" in p.name:
            continue
        sources.append((p, ext_lbls / f"{p.stem}.txt"))

    btc_imgs = REPO_DIR / "datasets" / "btc" / "train" / "images"
    btc_lbls = REPO_DIR / "datasets" / "btc" / "train" / "labels"
    for p in sorted(btc_imgs.glob("*"))[:1200]:
        sources.append((p, btc_lbls / f"{p.stem}.txt"))

    for img_p, lbl_p in sources:
        if all(len(v) >= max_per_cls for v in cutouts.values()):
            break
        if not lbl_p.exists():
            continue
        lines = [x.strip() for x in lbl_p.read_text(encoding="utf-8").splitlines() if x.strip()]
        needed = [ln for ln in lines if int(ln.split()[0]) in target_cls_ids]
        if not needed:
            continue
        im = cv2.imdecode(np.fromfile(img_p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        h, w = im.shape[:2]
        for ln in needed:
            parts = ln.split()
            cid = int(parts[0])
            if len(cutouts[cid]) >= max_per_cls:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            pw, ph = bw * w, bh * h
            if pw < 28 or ph < 28 or pw > w * 0.65 or ph > h * 0.65:
                continue
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            crop, alpha = grabcut_cutout(im, x1, y1, x2, y2)
            if crop is not None:
                cutouts[cid].append((crop, alpha))

    print("Harvested cutouts:", {CLASSES[k]: len(v) for k, v in cutouts.items()}, flush=True)
    return cutouts


def composite_cup_and_toycar(real_paths, real_boxes, cutouts):
    """Composite cup (1) & toy_car (6) onto the 76 real OV7670 backgrounds (2 variants each = 152 images)."""
    rng = random.Random(20261127)
    np_rng = np.random.RandomState(20261127)
    comp_records = []  # (parent_stem, img_path, lbl_path)
    comp_cls_counts = Counter()

    for p in real_paths:
        base_im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        base_boxes = list(real_boxes[p.stem])
        bg_mean = base_im.astype(np.float32).mean(axis=(0, 1))

        for v_idx in range(2):
            canvas = base_im.copy().astype(np.float32)
            new_boxes = [(fc, [x1, y1, x2, y2]) for fc, _, (x1, y1, x2, y2) in base_boxes]

            # Paste 1 cup + 1 toy_car (and occasionally 1 extra)
            paste_plan = [1, 6]
            if rng.random() < 0.45:
                paste_plan.append(rng.choice([1, 6]))

            for cid in paste_plan:
                if not cutouts[cid]:
                    continue
                crop, alpha = rng.choice(cutouts[cid])
                if rng.random() < 0.5:
                    crop = np.ascontiguousarray(crop[:, ::-1])
                    alpha = np.ascontiguousarray(alpha[:, ::-1])

                # Target size realistic for OV7670 320x240 tabletop
                target_w = rng.randint(44, 108)
                scale = target_w / max(1, crop.shape[1])
                target_h = max(24, int(round(crop.shape[0] * scale)))
                if target_h > 135:
                    scale = 135.0 / crop.shape[0]
                    target_h = 135
                    target_w = max(24, int(round(crop.shape[1] * scale)))

                c_rs = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32)
                a_rs = cv2.resize(alpha, (target_w, target_h), interpolation=cv2.INTER_LINEAR)[..., None]

                # Match cutout color temperature & brightness to real OV7670 background
                fg_mean = c_rs.mean(axis=(0, 1)) + 1e-4
                tint = np.clip(bg_mean / fg_mean, 0.72, 1.35)
                c_rs = np.clip(c_rs * (0.65 + 0.35 * tint), 0.0, 255.0)

                # Find non-overlapping placement on tabletop
                placed = False
                for _ in range(25):
                    px = rng.randint(6, IMG_W - target_w - 6)
                    py = rng.randint(12, IMG_H - target_h - 6)
                    cand_box = [px / IMG_W, py / IMG_H, (px + target_w) / IMG_W, (py + target_h) / IMG_H]
                    if all(iou_box(cand_box, eb) < 0.12 for _, eb in new_boxes):
                        # Subtle contact shadow under object
                        sh_y1 = min(IMG_H, py + int(target_h * 0.75))
                        sh_y2 = min(IMG_H, py + target_h + 4)
                        if sh_y2 > sh_y1:
                            canvas[sh_y1:sh_y2, px:px + target_w] *= 0.86

                        roi = canvas[py:py + target_h, px:px + target_w]
                        canvas[py:py + target_h, px:px + target_w] = a_rs * c_rs + (1.0 - a_rs) * roi
                        new_boxes.append((cid, cand_box))
                        placed = True
                        break
                if not placed:
                    continue

            # Match OV7670 slight sensor grain & JPEG compression (~15 KB)
            noise = np_rng.normal(0.0, 2.2, size=canvas.shape).astype(np.float32)
            out_u8 = np.clip(canvas + noise, 0.0, 255.0).astype(np.uint8)
            q = rng.randint(66, 76)
            out_name = f"{p.stem}_comp_{v_idx}.jpg"
            out_img_p = COMP_IMG_DIR / out_name
            out_lbl_p = COMP_LBL_DIR / f"{Path(out_name).stem}.txt"

            cv2.imwrite(out_img_p.as_posix(), out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            lbl_lines = []
            for fc, (x1, y1, x2, y2) in new_boxes:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                bw, bh = (x2 - x1), (y2 - y1)
                lbl_lines.append(f"{fc} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                comp_cls_counts[CLASSES[fc]] += 1
            out_lbl_p.write_text("\n".join(lbl_lines), encoding="utf-8")
            comp_records.append((p.stem, out_img_p, out_lbl_p))

    # Visual grid for composite images
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 255, 255)]
    for page in range(min(3, (len(comp_records) + 19) // 20)):
        chunk = comp_records[page * 20:(page + 1) * 20]
        canvas = np.zeros((4 * IMG_H, 5 * IMG_W, 3), dtype=np.uint8)
        for k, (_, ip, lp) in enumerate(chunk):
            r_idx, c_idx = k // 5, k % 5
            im = cv2.imdecode(np.fromfile(ip.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
            for ln in lp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                fc, cx, cy, bw, bh = map(float, ln.split())
                fc = int(fc)
                p1 = (int((cx - bw / 2) * IMG_W), int((cy - bh / 2) * IMG_H))
                p2 = (int((cx + bw / 2) * IMG_W), int((cy + bh / 2) * IMG_H))
                cv2.rectangle(im, p1, p2, colors[fc], 2)
                cv2.putText(im, CLASSES[fc], (p1[0], max(14, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colors[fc], 1)
            canvas[r_idx * IMG_H:(r_idx + 1) * IMG_H, c_idx * IMG_W:(c_idx + 1) * IMG_W] = im
        cv2.imwrite((REAL_VIS_DIR / f"comp_grid_{page}.jpg").as_posix(), canvas)

    print(f"Generated {len(comp_records)} composite real-OV7670 images (320x240), class counts:", dict(comp_cls_counts), flush=True)
    return comp_records, comp_cls_counts


def copy_as_ov7670_jpg(src_img: Path, dst_jpg: Path, jpg_quality=74):
    """Ensure every image in Kaggle bundle is 320x240 .jpg matching data_chup.zip."""
    if src_img.suffix.lower() in (".jpg", ".jpeg"):
        im = cv2.imdecode(np.fromfile(src_img.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is not None and im.shape[:2] == (IMG_H, IMG_W):
            dst_jpg.write_bytes(src_img.read_bytes())
            return True
    im = cv2.imdecode(np.fromfile(src_img.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return False
    if im.shape[:2] != (IMG_H, IMG_W):
        im = cv2.resize(im, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst_jpg.as_posix(), im, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality])
    return True


def build_kaggle_bundle(real_paths, comp_records):
    """Assemble self-contained datasets/kaggle_cv_dataset/ (all 320x240 .jpg) + zip."""
    if KAGGLE_DIR.exists():
        shutil.rmtree(KAGGLE_DIR)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (KAGGLE_DIR / sub).mkdir(parents=True, exist_ok=True)

    btc_root = REPO_DIR.parent / "Vòng sơ loại"
    btc_tr_names = [x.strip() for x in (btc_root / "splits" / "train.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    btc_va_names = [x.strip() for x in (btc_root / "splits" / "val.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    btc_va_stems = {Path(n).stem for n in btc_va_names}

    manifest = {"train": [], "val": []}  # (filename, source_group, weight, repeat_hint)

    def add_item(split, out_stem, src_img, src_lbl, group, weight, repeat):
        dst_img = KAGGLE_DIR / "images" / split / f"{out_stem}.jpg"
        dst_lbl = KAGGLE_DIR / "labels" / split / f"{out_stem}.txt"
        if not copy_as_ov7670_jpg(src_img, dst_img):
            return
        dst_lbl.write_text(src_lbl.read_text(encoding="utf-8") if src_lbl.exists() else "", encoding="utf-8")
        manifest[split].append({"file": f"{out_stem}.jpg", "group": group, "weight": weight, "repeat": repeat})

    # 1. BTC train & val
    for n in btc_tr_names:
        st = Path(n).stem
        add_item("train", f"btc_{st}", REPO_DIR / "datasets" / "btc" / "train" / "images" / n,
                 REPO_DIR / "datasets" / "btc" / "train" / "labels" / f"{st}.txt", "btc", 1.0, 1)
    for n in btc_va_names:
        st = Path(n).stem
        add_item("val", f"btc_{st}", REPO_DIR / "datasets" / "btc" / "train" / "images" / n,
                 REPO_DIR / "datasets" / "btc" / "train" / "labels" / f"{st}.txt", "btc_val", 1.0, 1)

    # 2. BTC Test 4-View WBF TTA
    tta_lbl_dir = REPO_DIR / "datasets" / "cv_btc_tta" / "labels"
    for p in sorted((REPO_DIR / "datasets" / "btc" / "test" / "images").glob("*")):
        lp = tta_lbl_dir / f"{p.stem}.txt"
        if lp.exists():
            add_item("train", f"tta_{p.stem}", p, lp, "btc_tta", 0.80, 1)

    # 3. External curated + multi-object OV7670
    ext_dir = REPO_DIR / "datasets" / "cv_ext"
    for n in [x.strip() for x in (ext_dir / "train_ext.txt").read_text(encoding="utf-8").splitlines() if x.strip()]:
        st = Path(n).stem
        add_item("train", f"ext_{st}", ext_dir / "images" / n, ext_dir / "labels" / f"{st}.txt", "ext", 1.35, 16)
    for n in [x.strip() for x in (ext_dir / "val_ext.txt").read_text(encoding="utf-8").splitlines() if x.strip()]:
        st = Path(n).stem
        add_item("val", f"ext_{st}", ext_dir / "images" / n, ext_dir / "labels" / f"{st}.txt", "ext_val", 1.0, 1)

    # 4. OV7670 BTC noisy multi-object (train-only)
    ov_btc_dir = REPO_DIR / "datasets" / "ov7670_btc_noisy"
    for p in sorted((ov_btc_dir / "images").glob("*.jpg")):
        if p.stem.removesuffix("_ov7670") in btc_va_stems:
            continue
        add_item("train", p.stem, p, ov_btc_dir / "labels" / f"{p.stem}.txt", "ov_btc", 1.15, 3)

    # 5. Real 76 OV7670 photos + 152 composites (group split: 56 train / 20 val)
    rng = random.Random(2026)
    real_stems = [p.stem for p in real_paths]
    rng.shuffle(real_stems)
    val_real_stems = set(real_stems[:20])

    for p in real_paths:
        sp = "val" if p.stem in val_real_stems else "train"
        rep = 20 if sp == "train" else 1
        add_item(sp, p.stem, p, REAL_LBL_DIR / f"{p.stem}.txt", "ov7670_real", 1.50, rep)

    for parent_stem, ip, lp in comp_records:
        sp = "val" if parent_stem in val_real_stems else "train"
        rep = 12 if sp == "train" else 1
        add_item(sp, ip.stem, ip, lp, "ov7670_comp", 1.40, rep)

    (KAGGLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary = {
        "train_unique": len(manifest["train"]),
        "val_unique": len(manifest["val"]),
        "train_by_group": dict(Counter(x["group"] for x in manifest["train"])),
        "val_by_group": dict(Counter(x["group"] for x in manifest["val"])),
        "resolution": "320x240 (.jpg)",
    }
    (KAGGLE_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Kaggle dataset summary:", json.dumps(summary, indent=2), flush=True)

    # Create zip for direct Kaggle Dataset upload
    if KAGGLE_ZIP.exists():
        KAGGLE_ZIP.unlink()
    shutil.make_archive(str(KAGGLE_ZIP.with_suffix("")), "zip", str(KAGGLE_DIR))
    print(f"Created Kaggle upload zip: {KAGGLE_ZIP} ({KAGGLE_ZIP.stat().st_size / (1024*1024):.2f} MB)", flush=True)


def main():
    real_paths = extract_76_real_photos()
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
    real_boxes, _ = auto_label_real_photos(real_paths, coco_model, world_model)
    cutouts = harvest_cutouts(target_cls_ids=(1, 6), max_per_cls=35)
    comp_records, _ = composite_cup_and_toycar(real_paths, real_boxes, cutouts)
    build_kaggle_bundle(real_paths, comp_records)


if __name__ == "__main__":
    main()
