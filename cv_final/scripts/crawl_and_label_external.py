"""
Crawl clean real-world tabletop images across all 7 target classes (+ empty desk/floor hard negatives)
via Wikimedia Commons `intitle:` search + Flickr Public JSON Feeds,
strictly reject piles/crowds, cartoons/drawings, clutter, and duplicates,
auto-label with COCO YOLO11m + YOLOv8s-Worldv2, and split into stratified train_ext / val_ext.
"""
import json
import time
import hashlib
import random
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import requests
from ultralytics import YOLO, YOLOWorld

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
OUT_DIR = REPO_DIR / "cv_final" / "data_ext"
RAW_DIR = OUT_DIR / "raw"
IMG_DIR = OUT_DIR / "images"
LBL_DIR = OUT_DIR / "labels"
VIS_DIR = OUT_DIR / "vis_check"

for d in [RAW_DIR, IMG_DIR, LBL_DIR, VIS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]

WIKI_SEARCH = {
    "bottle": ['intitle:"water bottle" filetype:bitmap', 'intitle:"plastic bottle" filetype:bitmap'],
    "cup": ['intitle:"coffee mug" filetype:bitmap', 'intitle:"coffee cup" filetype:bitmap'],
    "phone": ['intitle:"smartphone" filetype:bitmap', 'intitle:"mobile phone" filetype:bitmap'],
    "book": ['intitle:"paperback" filetype:bitmap', 'intitle:"hardcover book" filetype:bitmap'],
    "mouse": [
        'intitle:"computer mouse" filetype:bitmap',
        'intitle:"wireless mouse" filetype:bitmap',
        'intitle:"optical mouse" filetype:bitmap',
    ],
    "box": [
        'intitle:"cardboard box" filetype:bitmap',
        'intitle:"shipping box" filetype:bitmap',
        'intitle:"corrugated box" filetype:bitmap',
        'intitle:"parcel box" filetype:bitmap',
    ],
    "toy_car": [
        'intitle:"toy car" filetype:bitmap',
        'intitle:"model car" filetype:bitmap',
        'intitle:"matchbox" intitle:"car" filetype:bitmap',
        'intitle:"diecast" intitle:"car" filetype:bitmap',
    ],
    "hard": ['intitle:"wood texture" filetype:bitmap', 'intitle:"wooden table" filetype:bitmap'],
}

FLICKR_TAGS = {
    "mouse": ["computermouse", "wirelessmouse", "opticalmouse"],
    "box": ["cardboardbox", "shippingbox", "parcelbox"],
    "toy_car": ["toycar", "diecastcar", "modelcar,toy", "matchboxcar"],
    "cup": ["coffeemug"],
    "bottle": ["waterbottle"],
    "phone": ["smartphone"],
    "book": ["book,table"],
    "hard": ["woodtexture", "tiledfloor"],
}

COCO_TO_TARGET = {39: 0, 41: 1, 67: 2, 73: 3, 64: 4}
COCO_CLUTTER_FORBID = {0, 15, 16, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 62, 63, 66}
COCO_STREET_CONTEXT = {0, 1, 3, 5, 7, 9, 10, 11, 12, 13}
BAD_TITLE_WORDS = ("diagram", "sketch", "logo", "icon", "svg", "chart", "map", "cartoon", "clipart", "vector", "trash", "garbage", "recycle")


def fetch_wiki_search(q, limit=25):
    urls = []
    hdr = {"User-Agent": "EdgeAIChallengeDataBot/1.0 (https://github.com/dut-anhtu24/dut-sota-edge-ai)"}
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": q,
                "gsrlimit": limit,
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "iiurlwidth": 640,
                "format": "json",
            },
            headers=hdr,
            timeout=9,
        )
        if r.status_code == 200:
            for p in r.json().get("query", {}).get("pages", {}).values():
                title_l = p.get("title", "").lower()
                if any(bw in title_l for bw in BAD_TITLE_WORDS):
                    continue
                ii = p.get("imageinfo", [{}])[0]
                mime = ii.get("mime", "")
                if "jpeg" in mime or "png" in mime or "webp" in mime:
                    u = ii.get("thumburl") or ii.get("url")
                    if u:
                        urls.append((u, ii.get("url")))
        time.sleep(0.1)
    except Exception:
        pass
    return urls


def fetch_flickr(tag_csv):
    urls = []
    hdr = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(
            "https://www.flickr.com/services/feeds/photos_public.gne",
            params={"tags": tag_csv, "tagmode": "all", "format": "json", "nojsoncallback": 1},
            headers=hdr,
            timeout=8,
        )
        if r.status_code == 200:
            for it in r.json().get("items", []):
                u = it.get("media", {}).get("m")
                if u:
                    urls.append((u.replace("_m.jpg", "_z.jpg"), u))
        time.sleep(0.1)
    except Exception:
        pass
    return urls


def download_one(args):
    tag, idx, primary_url, fallback_url = args
    key_url = primary_url or fallback_url
    h = hashlib.md5(key_url.encode("utf-8")).hexdigest()[:10]
    out_p = RAW_DIR / f"{tag}_wk_{idx:03d}_{h}.jpg"
    if out_p.exists() and out_p.stat().st_size > 3000:
        return out_p
    hdr = {"User-Agent": "EdgeAIChallengeDataBot/1.0 (https://github.com/dut-anhtu24/dut-sota-edge-ai)"}
    for u in [u for u in (primary_url, fallback_url) if u]:
        try:
            r = requests.get(u, headers=hdr, timeout=7)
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


def main():
    tasks = []
    seen = set()
    for tag in TARGET_CLASSES + ["hard"]:
        pairs = []
        for q in WIKI_SEARCH.get(tag, []):
            pairs.extend(fetch_wiki_search(q, limit=25))
        for ft in FLICKR_TAGS.get(tag, []):
            pairs.extend(fetch_flickr(ft))
        uniq = []
        for u, fb in pairs:
            k = u or fb
            if k not in seen:
                seen.add(k)
                uniq.append((u, fb))
        print(f"Source group '{tag}': {len(uniq)} URLs", flush=True)
        for idx, (u, fb) in enumerate(uniq[:75]):
            tasks.append((tag, idx, u, fb))

    print(f"Downloading / verifying {len(tasks)} external images in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(download_one, tasks))
    raw_paths = sorted(RAW_DIR.glob("*.jpg"))
    print(f"Total raw 320x240 images available: {len(raw_paths)}", flush=True)

    print("Running strict COCO YOLO11m + YOLOv8s-Worldv2 clutter/pile/drawing filter...", flush=True)
    coco_model = YOLO("yolo11m.pt")
    world_model = YOLOWorld("yolov8s-worldv2.pt")
    world_prompts = [
        "water bottle",
        "cup or coffee mug",
        "smartphone or mobile phone",
        "book or notebook",
        "computer mouse",
        "cardboard box",
        "toy car",
    ]
    world_model.set_classes(world_prompts)

    for old_f in list(IMG_DIR.glob("*")) + list(LBL_DIR.glob("*")) + list(VIS_DIR.glob("*")):
        old_f.unlink()

    seen_hashes = set()
    candidates = []

    for p in raw_paths:
        tag = "toy_car" if p.name.startswith("toy_car_") else p.name.split("_")[0]
        im = cv2.imdecode(np.fromfile(p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue

        # Dedup identical/near-identical images
        dh = dhash(im)
        if dh in seen_hashes:
            continue

        # Reject flat white cutouts, cartoons, and line drawings
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        white_frac = float(((im[:, :, 0] > 238) & (im[:, :, 1] > 238) & (im[:, :, 2] > 238)).mean())
        border = np.concatenate([im[0, :], im[-1, :], im[:, 0], im[:, -1]], axis=0)
        if (border.mean() > 246 and border.std() < 4.0) or (white_frac > 0.62 and hsv[:, :, 1].mean() < 22):
            continue

        r_coco = coco_model.predict(im, imgsz=480, conf=0.16, verbose=False, device=0)[0]
        r_world = world_model.predict(im, imgsz=480, conf=0.16, verbose=False, device=0)[0]

        clutter_area = 0.0
        street_hits = 0
        raw_target_boxes = []
        coco_valid = []
        coco_toycar_cars = []
        coco_suitcase_boxes = []

        if r_coco.boxes is not None and len(r_coco.boxes):
            for c, s, b in zip(r_coco.boxes.cls, r_coco.boxes.conf, r_coco.boxes.xyxyn):
                ci, sf = int(c), float(s)
                x1, y1, x2, y2 = b.tolist()
                area = (x2 - x1) * (y2 - y1)

                if ci in COCO_TO_TARGET:
                    raw_target_boxes.append((COCO_TO_TARGET[ci], sf, [x1, y1, x2, y2]))
                    if sf >= 0.42:
                        coco_valid.append((COCO_TO_TARGET[ci], sf, [x1, y1, x2, y2]))
                    continue

                if tag == "toy_car" and ci in (2, 7) and sf >= 0.35:
                    coco_toycar_cars.append((6, sf, [x1, y1, x2, y2]))
                    continue

                if tag == "box" and ci == 28 and sf >= 0.30:
                    coco_suitcase_boxes.append((5, sf, [x1, y1, x2, y2]))
                    continue

                if tag == "mouse" and ci in (62, 63, 66) and area < 0.25:
                    continue

                if tag == "toy_car" and ci in COCO_STREET_CONTEXT and sf >= 0.30 and area >= 0.04:
                    street_hits += 1

                if ci in COCO_CLUTTER_FORBID and sf >= 0.28 and area >= 0.035:
                    clutter_area += area
                elif ci not in COCO_TO_TARGET and ci not in (56, 60) and sf >= 0.32 and area >= 0.05:
                    clutter_area += area

        if clutter_area > 0.10 or (tag == "toy_car" and street_hits > 0):
            continue

        if tag == "hard":
            has_obj = len(raw_target_boxes) > 0 or len(coco_toycar_cars) > 0
            if r_world.boxes is not None:
                for s in r_world.boxes.conf:
                    if float(s) >= 0.22:
                        has_obj = True
            if not has_obj:
                seen_hashes.add(dh)
                candidates.append((p, [], "hard", 1.0))
            continue

        world_low, world_valid = [], []
        if r_world.boxes is not None and len(r_world.boxes):
            for c, s, b in zip(r_world.boxes.cls, r_world.boxes.conf, r_world.boxes.xyxyn):
                ci, sf = int(c), float(s)
                box = b.tolist()
                world_low.append((ci, sf, box))
                if sf >= 0.30:
                    world_valid.append((ci, sf, box))

        final_boxes = []
        for ci, sf, box in coco_valid:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if 0.008 <= area <= 0.85:
                if sf >= 0.48 or any(wc == ci and iou_box(box, wb) >= 0.40 for wc, _, wb in world_valid):
                    final_boxes.append((ci, sf, box))

        if tag == "toy_car":
            for ci, sf, box in coco_toycar_cars:
                area = (box[2] - box[0]) * (box[3] - box[1])
                if 0.015 <= area <= 0.82 and any(wc == 6 and ws >= 0.32 and iou_box(box, wb) >= 0.35 for wc, ws, wb in world_valid):
                    final_boxes.append((6, sf, box))

        if tag == "box":
            for ci, sf, box in coco_suitcase_boxes:
                area = (box[2] - box[0]) * (box[3] - box[1])
                if 0.015 <= area <= 0.82 and any(wc == 5 and ws >= 0.32 and iou_box(box, wb) >= 0.35 for wc, ws, wb in world_valid):
                    final_boxes.append((5, sf, box))

        tag_id = TARGET_CLASSES.index(tag) if tag in TARGET_CLASSES else -1
        for wc, ws, wb in world_valid:
            area = (wb[2] - wb[0]) * (wb[3] - wb[1])
            if area < 0.01 or area > 0.82:
                continue
            min_w_conf = 0.40 if (wc == tag_id and wc in (5, 6)) else 0.52
            if ws < min_w_conf:
                continue
            if not any(iou_box(wb, fb) >= 0.30 for _, _, fb in final_boxes):
                final_boxes.append((wc, ws, wb))

        # Anti-pile check: reject if there are >= 2 low-confidence unlabeled target detections outside final_boxes
        if not (1 <= len(final_boxes) <= 3):
            continue
        if tag_id >= 0 and not any(fc == tag_id for fc, _, _ in final_boxes):
            continue

        unlabeled_extra = 0
        for rc, rs, rb in raw_target_boxes + world_low:
            if rs >= 0.22 and not any(iou_box(rb, fb) >= 0.25 for _, _, fb in final_boxes):
                unlabeled_extra += 1
        if unlabeled_extra >= 2:
            continue

        seen_hashes.add(dh)
        score_rank = sum(fs for _, fs, _ in final_boxes) / len(final_boxes)
        candidates.append((p, final_boxes, TARGET_CLASSES[tag_id] if tag_id >= 0 else TARGET_CLASSES[final_boxes[0][0]], score_rank))

    # Balance across groups (keep top 30 per group by detection confidence)
    by_grp = defaultdict(list)
    for item in candidates:
        by_grp[item[2]].append(item)

    kept_records = []
    cls_counter = Counter()
    hard_neg_count = 0

    for grp, items in sorted(by_grp.items()):
        items.sort(key=lambda x: x[3], reverse=True)
        for p, final_boxes, grp_name, _ in items[:30]:
            dst = IMG_DIR / p.name
            dst.write_bytes(p.read_bytes())
            lbl_lines = []
            for fc, fs, (x1, y1, x2, y2) in final_boxes:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                bw, bh = (x2 - x1), (y2 - y1)
                lbl_lines.append(f"{fc} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                cls_counter[fc] += 1
            if not final_boxes:
                hard_neg_count += 1
            (LBL_DIR / f"{p.stem}.txt").write_text("\n".join(lbl_lines), encoding="utf-8")
            kept_records.append((dst, final_boxes, grp_name))

    # Stratified split ~70% train_ext / ~30% val_ext
    rng = random.Random(2026)
    by_grp_kept = defaultdict(list)
    for dst, bxs, grp in kept_records:
        by_grp_kept[grp].append(dst.name)

    train_files, val_files = [], []
    for grp, names in sorted(by_grp_kept.items()):
        names = sorted(names)
        rng.shuffle(names)
        n_val = max(1, int(round(len(names) * 0.28))) if len(names) >= 4 else 0
        val_files.extend(names[:n_val])
        train_files.extend(names[n_val:])

    (OUT_DIR / "train_ext.txt").write_text("\n".join(sorted(train_files)), encoding="utf-8")
    (OUT_DIR / "val_ext.txt").write_text("\n".join(sorted(val_files)), encoding="utf-8")

    # Visual inspection sheets showing ALL 8 groups evenly
    colors = [(0,0,255), (0,200,0), (255,0,0), (0,165,255), (255,0,255), (255,255,0), (0,255,255)]
    inspect_list = []
    for grp in sorted(by_grp_kept.keys()):
        grp_recs = [r for r in kept_records if r[2] == grp]
        inspect_list.extend(grp_recs[:10])

    for page in range((len(inspect_list) + 19) // 20):
        chunk = inspect_list[page * 20:(page + 1) * 20]
        canvas = np.zeros((4 * 240, 5 * 320, 3), dtype=np.uint8)
        for k, (img_p, bxs, grp) in enumerate(chunk):
            r_idx, c_idx = k // 5, k % 5
            im = cv2.imdecode(np.fromfile(img_p.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
            for fc, fs, (x1, y1, x2, y2) in bxs:
                p1 = (int(x1 * 320), int(y1 * 240))
                p2 = (int(x2 * 320), int(y2 * 240))
                cv2.rectangle(im, p1, p2, colors[fc], 2)
                cv2.putText(im, f"{TARGET_CLASSES[fc]}:{fs:.2f}", (p1[0], max(14, p1[1] - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[fc], 1, cv2.LINE_AA)
            if not bxs:
                cv2.putText(im, "HARD_NEG (0)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(im, img_p.name[:20], (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            canvas[r_idx * 240:(r_idx + 1) * 240, c_idx * 320:(c_idx + 1) * 320] = im
        cv2.imwrite((VIS_DIR / f"grid_{page}.jpg").as_posix(), canvas)

    summary = {
        "total_raw": len(raw_paths),
        "kept_clean_images": len(kept_records),
        "train_ext": len(train_files),
        "val_ext": len(val_files),
        "hard_negatives": hard_neg_count,
        "class_counts": {TARGET_CLASSES[k]: v for k, v in sorted(cls_counter.items())},
        "group_counts": {g: len(v) for g, v in sorted(by_grp_kept.items())},
        "vis_pages": (len(inspect_list) + 19) // 20,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("CRAWL & LABEL SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
