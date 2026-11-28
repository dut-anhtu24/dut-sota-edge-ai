"""
Cross-Scale, Threaded-Prefetch + GPU-Augmented 2-Stage FP32 -> Fused FakeQuantize QAT Pipeline
for YOLOMicroESP32 (112,972 params, [1, 30, 40, 12], ESP32-S3 OV7670 Final Round).

Fast & Windows-RAM-Safe Design:
- Zero 2.34 GB uncompressed memmap swap & zero spawned DataLoader processes (keeps free RAM > 3.5 GB).
- Pre-caches tiny EXT images (~4 MB) & compressed val image bytes (~95 MB) in RAM; reads BTC train
  JPG/PNGs on 4 worker threads (GIL-free cv2.imdecode) prefetched 2 batches ahead of GPU!
- Vectorized CUDA OV7670 domain simulator (`GPUOV7670Augmentor`): AWB drift, saturation, specular glare,
  3x3 defocus blur, Gaussian noise, RGB565 5-6-5 quantization, BGR->RGB float32 in <1 ms/batch.
- Cross-Scale Bridging: Resize-Mosaic-4, BTC Zoom-In Crop, EXT Scale-Down Composite onto wood/tile
  surfaces, head size prior -1.1 (0.25), and soft 3x3 center neg-weight (0.12) for objects >= 0.22.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gc
import json
import math
import time
import queue
import random
import threading
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn

from model_yolo_micro import (
    YOLOMicroESP32,
    FusedYOLOMicroQAT,
    export_fused_to_keras_and_tflite,
    export_to_c_arrays,
)

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
BTC_ROOT = REPO_DIR.parent / "Vòng sơ loại"
BTC_DATA = REPO_DIR / "datasets" / "btc"
BTC_SPLITS = BTC_ROOT / "splits"
TTA_LBL_DIR = REPO_DIR / "datasets" / "cv_btc_tta" / "labels"
EXT_DIR = REPO_DIR / "datasets" / "cv_ext"
OV_BTC_DIR = REPO_DIR / "datasets" / "ov7670_btc_noisy"
ART_DIR = REPO_DIR / "cv_final" / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
NUM_CLASSES = len(CLASSES)
IMG_W, IMG_H = 320, 240
GRID_W, GRID_H = 40, 30

_TLS = threading.local()


def get_rng():
    rng = getattr(_TLS, "rng", None)
    if rng is None:
        rng = np.random.default_rng()
        _TLS.rng = rng
    return rng


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_bgr(path: Path):
    im = cv2.imdecode(np.fromfile(path.as_posix(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is not None and (im.shape[1] != IMG_W or im.shape[0] != IMG_H):
        im = cv2.resize(im, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return im


def read_labels(lbl_path: Path, is_pseudo=False):
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            conf = float(parts[5]) if (is_pseudo and len(parts) >= 6) else 1.0
            if 0 <= cls_id < NUM_CLASSES and bw > 0.004 and bh > 0.004:
                boxes.append([cls_id, cx, cy, bw, bh, min(1.0, max(0.5, conf)) if is_pseudo else 1.0])
    return boxes


# -------------------- CPU VAL SIMULATOR + GPU VECTORIZED AUGMENTOR -------------------- #
def simulate_ov7670_bgr_cpu(img_bgr: np.ndarray, rng: np.random.Generator, mild=True) -> np.ndarray:
    gain = rng.uniform(0.93 if mild else 0.85, 1.08 if mild else 1.16, size=(1, 1, 3)).astype(np.float32)
    bright = float(rng.uniform(0.88 if mild else 0.75, 1.12 if mild else 1.22))
    out = np.clip(img_bgr.astype(np.float32) * (gain * bright), 0, 255).astype(np.uint8)
    sat_scale = float(rng.uniform(0.75 if mild else 0.55, 1.08 if mild else 1.15))
    if abs(sat_scale - 1.0) > 0.05:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < (0.18 if mild else 0.32):
        overlay = out.copy()
        gx, gy = int(rng.integers(30, IMG_W - 30)), int(rng.integers(20, IMG_H - 20))
        ax, ay = int(rng.integers(18, 58)), int(rng.integers(12, 42))
        cv2.ellipse(overlay, (gx, gy), (ax, ay), float(rng.uniform(0, 180)), 0, 360, (255, 255, 255), -1)
        overlay = cv2.GaussianBlur(overlay, (15, 15), 0)
        alpha = float(rng.uniform(0.12, 0.24 if mild else 0.32))
        out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)
    if rng.random() < (0.28 if mild else 0.42):
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 0.85 if mild else 1.2)))
    if rng.random() < (0.30 if mild else 0.45):
        noise = rng.normal(0, float(rng.uniform(1.5, 3.5 if mild else 5.5)), size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < (0.75 if mild else 0.88):
        out[:, :, 0] &= 0xF8
        out[:, :, 1] &= 0xFC
        out[:, :, 2] &= 0xF8
    return out


class GPUOV7670Augmentor(nn.Module):
    """Vectorized CUDA OV7670 simulator: BGR uint8 [B,H,W,3] -> RGB float32 [B,3,H,W] in [0, 1]."""
    def __init__(self):
        super().__init__()
        yy = torch.linspace(0.0, 1.0, IMG_H).view(1, 1, IMG_H, 1)
        xx = torch.linspace(0.0, 1.0, IMG_W).view(1, 1, 1, IMG_W)
        self.register_buffer("yy", yy)
        self.register_buffer("xx", xx)

    @torch.no_grad()
    def forward(self, bgr_u8: torch.Tensor, augment=False, mild=False) -> torch.Tensor:
        x = bgr_u8[..., [2, 1, 0]].permute(0, 3, 1, 2).contiguous().float() * (1.0 / 255.0)
        if not augment:
            return x

        B = x.shape[0]
        dev = x.device
        p_ov = 0.65 if mild else 0.88
        apply_mask = (torch.rand((B, 1, 1, 1), device=dev) < p_ov).float()

        g_lo, g_hi = (0.93, 1.08) if mild else (0.85, 1.16)
        b_lo, b_hi = (0.88, 1.12) if mild else (0.75, 1.22)
        gain = torch.empty((B, 3, 1, 1), device=dev).uniform_(g_lo, g_hi)
        bright = torch.empty((B, 1, 1, 1), device=dev).uniform_(b_lo, b_hi)
        x_aug = (x * (gain * bright)).clamp_(0.0, 1.0)

        luma = 0.299 * x_aug[:, 0:1] + 0.587 * x_aug[:, 1:2] + 0.114 * x_aug[:, 2:3]
        s_lo, s_hi = (0.75, 1.08) if mild else (0.55, 1.15)
        sat = torch.empty((B, 1, 1, 1), device=dev).uniform_(s_lo, s_hi)
        x_aug = (luma + sat * (x_aug - luma)).clamp_(0.0, 1.0)

        gx = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.1, 0.9)
        gy = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.1, 0.9)
        rx = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.06, 0.20)
        ry = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.05, 0.18)
        glare_on = (torch.rand((B, 1, 1, 1), device=dev) < (0.18 if mild else 0.30)).float()
        glare_a = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.12, 0.25 if mild else 0.34) * glare_on
        blob = torch.exp(-(((self.xx - gx) / rx) ** 2 + ((self.yy - gy) / ry) ** 2))
        x_aug = (x_aug + glare_a * blob * (1.0 - x_aug)).clamp_(0.0, 1.0)

        blur_on = (torch.rand((B, 1, 1, 1), device=dev) < (0.25 if mild else 0.38)).float()
        x_blur = nn.functional.avg_pool2d(x_aug, kernel_size=3, stride=1, padding=1)
        x_aug = x_aug * (1.0 - blur_on) + x_blur * blur_on

        noise_on = (torch.rand((B, 1, 1, 1), device=dev) < (0.28 if mild else 0.42)).float()
        sigma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.006, 0.015 if mild else 0.024) * noise_on
        x_aug = (x_aug + torch.randn_like(x_aug) * sigma).clamp_(0.0, 1.0)

        rgb565_on = (torch.rand((B, 1, 1, 1), device=dev) < 0.82).float()
        x_565 = torch.stack([
            torch.round(x_aug[:, 0] * 31.0) / 31.0,
            torch.round(x_aug[:, 1] * 63.0) / 63.0,
            torch.round(x_aug[:, 2] * 31.0) / 31.0,
        ], dim=1)
        x_aug = x_aug * (1.0 - rgb565_on) + x_565 * rgb565_on

        return x * (1.0 - apply_mask) + x_aug * apply_mask


# -------------------- CPU GEOMETRY / SCALE-BRIDGING HELPERS -------------------- #
def zoom_in_crop_btc(im: np.ndarray, boxes: list, rng: np.random.Generator):
    if not boxes:
        return im, boxes
    _, cx0, cy0, _, _, _ = boxes[int(rng.integers(0, len(boxes)))]
    frac = float(rng.uniform(0.42, 0.72))
    cw, ch = int(IMG_W * frac), int(IMG_H * frac)
    x1_min, x1_max = max(0, int(cx0 * IMG_W - cw + 12)), min(IMG_W - cw, int(cx0 * IMG_W - 12))
    y1_min, y1_max = max(0, int(cy0 * IMG_H - ch + 12)), min(IMG_H - ch, int(cy0 * IMG_H - 12))
    if x1_max < x1_min or y1_max < y1_min:
        return im, boxes
    rx1, ry1 = int(rng.integers(x1_min, x1_max + 1)), int(rng.integers(y1_min, y1_max + 1))
    crop = cv2.resize(im[ry1:ry1 + ch, rx1:rx1 + cw], (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)

    out_boxes = []
    for c, cx, cy, bw, bh, wt in boxes:
        bx1, by1 = cx * IMG_W - bw * IMG_W * 0.5 - rx1, cy * IMG_H - bh * IMG_H * 0.5 - ry1
        bx2, by2 = cx * IMG_W + bw * IMG_W * 0.5 - rx1, cy * IMG_H + bh * IMG_H * 0.5 - ry1
        orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        cx1, cy1, cx2, cy2 = max(0.0, bx1), max(0.0, by1), min(float(cw), bx2), min(float(ch), by2)
        nw, nh = cx2 - cx1, cy2 - cy1
        if nw > 6.0 and nh > 6.0 and (nw * nh) / orig_area >= 0.35:
            out_boxes.append([c, ((cx1 + cx2) * 0.5) / cw, ((cy1 + cy2) * 0.5) / ch, nw / cw, nh / ch, wt])
    return (crop, out_boxes) if out_boxes else (im, boxes)


def scale_down_onto_tabletop(im: np.ndarray, boxes: list, hard_bgs: list, rng: np.random.Generator):
    if not boxes or not hard_bgs:
        return im, boxes
    bg = hard_bgs[int(rng.integers(0, len(hard_bgs)))].copy()
    sc = float(rng.uniform(0.36, 0.72))
    nw, nh = int(round(IMG_W * sc)), int(round(IMG_H * sc))
    ox, oy = int(rng.integers(0, IMG_W - nw + 1)), int(rng.integers(0, IMG_H - nh + 1))
    bg[oy:oy + nh, ox:ox + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    new_boxes = [[c, (ox + cx * nw) / IMG_W, (oy + cy * nh) / IMG_H, (bw * nw) / IMG_W, (bh * nh) / IMG_H, wt]
                 for c, cx, cy, bw, bh, wt in boxes]
    return bg, new_boxes


def fast_flip_and_shift(im: np.ndarray, boxes: list, rng: np.random.Generator, mild=False):
    if rng.random() < 0.5:
        im = np.ascontiguousarray(im[:, ::-1])
        boxes = [[c, 1.0 - cx, cy, bw, bh, wt] for c, cx, cy, bw, bh, wt in boxes]
    if rng.random() < (0.35 if mild else 0.45):
        h, w = IMG_H, IMG_W
        sc = float(rng.uniform(0.88 if mild else 0.78, 1.08 if mild else 1.12))
        tx = float(rng.uniform(-0.06 if mild else -0.09, 0.06 if mild else 0.09)) * w
        ty = float(rng.uniform(-0.06 if mild else -0.09, 0.06 if mild else 0.09)) * h
        M = np.array([[sc, 0.0, (1.0 - sc) * w * 0.5 + tx],
                      [0.0, sc, (1.0 - sc) * h * 0.5 + ty]], dtype=np.float32)
        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        new_boxes = []
        for c, cx, cy, bw, bh, wt in boxes:
            x1 = (cx - bw * 0.5) * w * sc + M[0, 2]
            y1 = (cy - bh * 0.5) * h * sc + M[1, 2]
            x2 = (cx + bw * 0.5) * w * sc + M[0, 2]
            y2 = (cy + bh * 0.5) * h * sc + M[1, 2]
            orig_area = max(1.0, (x2 - x1) * (y2 - y1))
            cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
            nw, nh = cx2 - cx1, cy2 - cy1
            if nw > 4.0 and nh > 4.0 and (nw * nh) / orig_area >= 0.35:
                new_boxes.append([c, ((cx1 + cx2) * 0.5) / w, ((cy1 + cy2) * 0.5) / h, nw / w, nh / h, wt])
        boxes = new_boxes
    return im, boxes


class EdgeDetDataset:
    def __init__(self, samples, augment=True, mosaic_prob=0.30, mild_aug=False, deterministic_ov7670=False, preload_val=False):
        self.samples = list(samples)
        self.augment = augment
        self.mosaic_prob = mosaic_prob
        self.mild_aug = mild_aug

        self.ext_cache = {}
        self.hard_bgs = []
        self.all_boxes = []
        self.val_imgs = None

        for idx, (p, lp, is_pseudo, sw, is_ext) in enumerate(self.samples):
            bxs = [[b[0], b[1], b[2], b[3], b[4], b[5] * sw] for b in read_labels(lp, is_pseudo=is_pseudo)]
            self.all_boxes.append(bxs)
            if is_ext and p.name not in self.ext_cache:
                im = read_bgr(p)
                self.ext_cache[p.name] = im
                if len(bxs) == 0:
                    self.hard_bgs.append(im)

        if preload_val:
            # 1,200 x 320x240x3 = 276 MB (tiny, cuts val eval to <0.5s!)
            self.val_imgs = []
            for idx, (p, *_) in enumerate(self.samples):
                im = self.ext_cache[p.name] if p.name in self.ext_cache else read_bgr(p)
                if deterministic_ov7670:
                    im = simulate_ov7670_bgr_cpu(im, np.random.default_rng(10000 + idx), mild=True)
                self.val_imgs.append(im)

    def __len__(self):
        return len(self.samples)

    def _get_bgr(self, idx):
        p = self.samples[idx][0]
        if p.name in self.ext_cache:
            return self.ext_cache[p.name]
        return read_bgr(p)

    def _load_resize_mosaic(self, idx, rng):
        indices = [idx] + [int(rng.integers(0, len(self.samples))) for _ in range(3)]
        xc = int(rng.integers(int(IMG_W * 0.35), int(IMG_W * 0.65)))
        yc = int(rng.integers(int(IMG_H * 0.35), int(IMG_H * 0.65)))
        canvas = np.empty((IMG_H, IMG_W, 3), dtype=np.uint8)
        all_boxes, weights = [], []

        quads = [(0, 0, xc, yc), (xc, 0, IMG_W, yc), (0, yc, xc, IMG_H), (xc, yc, IMG_W, IMG_H)]
        for q_idx, (qx1, qy1, qx2, qy2) in enumerate(quads):
            si = indices[q_idx]
            im_i = self._get_bgr(si)
            bxs_i = self.all_boxes[si]
            weights.append(self.samples[si][3])
            qw, qh = qx2 - qx1, qy2 - qy1
            q_im = cv2.resize(im_i, (qw, qh), interpolation=cv2.INTER_AREA)
            hflip = rng.random() < 0.5
            if hflip:
                q_im = q_im[:, ::-1]
            canvas[qy1:qy2, qx1:qx2] = q_im
            for c, cx, cy, bw, bh, wt in bxs_i:
                rcx = (1.0 - cx) if hflip else cx
                ncx = (qx1 + rcx * qw) / IMG_W
                ncy = (qy1 + cy * qh) / IMG_H
                nbw, nbh = (bw * qw) / IMG_W, (bh * qh) / IMG_H
                if nbw * IMG_W >= 6.0 and nbh * IMG_H >= 6.0:
                    all_boxes.append([c, ncx, ncy, nbw, nbh, wt])
        return canvas, all_boxes, float(np.mean(weights))

    def get_sample(self, idx):
        rng = get_rng()
        if self.augment:
            if self.mosaic_prob > 0 and rng.random() < self.mosaic_prob:
                im, boxes, img_w = self._load_resize_mosaic(idx, rng)
            else:
                im = self._get_bgr(idx).copy()
                boxes = self.all_boxes[idx]
                img_w = self.samples[idx][3]
                is_ext = self.samples[idx][4]
                if (not is_ext) and boxes and rng.random() < (0.20 if self.mild_aug else 0.38):
                    im, boxes = zoom_in_crop_btc(im, boxes, rng)
                elif is_ext and boxes and rng.random() < (0.35 if self.mild_aug else 0.52):
                    im, boxes = scale_down_onto_tabletop(im, boxes, self.hard_bgs, rng)
            im, boxes = fast_flip_and_shift(im, boxes, rng, mild=self.mild_aug)
        else:
            im = self.val_imgs[idx] if self.val_imgs is not None else self._get_bgr(idx)
            boxes = self.all_boxes[idx]
            img_w = self.samples[idx][3]

        tgt_mask = np.zeros((GRID_H, GRID_W), dtype=bool)
        tgt_box = np.zeros((GRID_H, GRID_W, 4), dtype=np.float32)
        tgt_cls = np.zeros((GRID_H, GRID_W), dtype=np.int64)
        tgt_wt = np.full((GRID_H, GRID_W), float(img_w), dtype=np.float32)

        boxes_sorted = sorted(boxes, key=lambda b: b[3] * b[4], reverse=True)
        large_centers = []
        for c, cx, cy, bw, bh, wt in boxes_sorted:
            ix = min(GRID_W - 1, max(0, int(cx * GRID_W)))
            iy = min(GRID_H - 1, max(0, int(cy * GRID_H)))
            tgt_mask[iy, ix] = True
            tgt_box[iy, ix] = (cx, cy, bw, bh)
            tgt_cls[iy, ix] = int(c)
            tgt_wt[iy, ix] = float(wt)

            # Multi-candidate positive assignment (YOLOv5/v8 style neighboring cells for bold recall)
            fx = cx * GRID_W - ix
            fy = cy * GRID_H - iy
            candidates = []
            if fx > 0.40 and ix + 1 < GRID_W:
                candidates.append((ix + 1, iy))
            if fx < 0.60 and ix - 1 >= 0:
                candidates.append((ix - 1, iy))
            if fy > 0.40 and iy + 1 < GRID_H:
                candidates.append((ix, iy + 1))
            if fy < 0.60 and iy - 1 >= 0:
                candidates.append((ix, iy - 1))

            for nx, ny in candidates:
                if not tgt_mask[ny, nx]:
                    tgt_mask[ny, nx] = True
                    tgt_box[ny, nx] = (cx, cy, bw, bh)
                    tgt_cls[ny, nx] = int(c)
                    tgt_wt[ny, nx] = float(wt) * 0.85

            if max(bw, bh) >= 0.18:
                large_centers.append((ix, iy))

        for ix, iy in large_centers:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = ix + dx, iy + dy
                    if 0 <= nx < GRID_W and 0 <= ny < GRID_H and not tgt_mask[ny, nx]:
                        tgt_wt[ny, nx] = min(float(tgt_wt[ny, nx]), 0.08)

        return np.ascontiguousarray(im), tgt_mask, tgt_box, tgt_cls, tgt_wt, boxes


class ThreadedBatchLoader:
    """Thread-prefetched batch loader: 4 GIL-free OpenCV threads feed GPU asynchronously with zero RAM bloat."""
    def __init__(self, dataset: EdgeDetDataset, batch_size=64, shuffle=True, drop_last=False, num_threads=4):
        self.ds = dataset
        self.bs = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.num_threads = num_threads

    def _assemble_batch(self, pool, idxs):
        items = list(pool.map(self.ds.get_sample, idxs))
        imgs = torch.from_numpy(np.stack([it[0] for it in items], axis=0))
        masks = torch.from_numpy(np.stack([it[1] for it in items], axis=0))
        boxes = torch.from_numpy(np.stack([it[2] for it in items], axis=0))
        clss = torch.from_numpy(np.stack([it[3] for it in items], axis=0))
        wts = torch.from_numpy(np.stack([it[4] for it in items], axis=0))
        raw_boxes = [it[5] for it in items]
        return imgs, masks, boxes, clss, wts, raw_boxes

    def __iter__(self):
        idxs = list(range(len(self.ds)))
        if self.shuffle:
            random.shuffle(idxs)
        batches = [idxs[i:i + self.bs] for i in range(0, len(idxs), self.bs)
                   if (not self.drop_last or i + self.bs <= len(idxs))]

        if self.num_threads <= 1:
            for bi in batches:
                items = [self.ds.get_sample(i) for i in bi]
                yield (
                    torch.from_numpy(np.stack([it[0] for it in items], axis=0)),
                    torch.from_numpy(np.stack([it[1] for it in items], axis=0)),
                    torch.from_numpy(np.stack([it[2] for it in items], axis=0)),
                    torch.from_numpy(np.stack([it[3] for it in items], axis=0)),
                    torch.from_numpy(np.stack([it[4] for it in items], axis=0)),
                    [it[5] for it in items],
                )
            return

        q = queue.Queue(maxsize=2)
        stop_ev = threading.Event()

        def producer():
            try:
                with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
                    for bi in batches:
                        if stop_ev.is_set():
                            break
                        q.put(self._assemble_batch(pool, bi))
            except Exception as e:
                q.put(e)
            finally:
                q.put(None)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_ev.set()
            t.join(timeout=2)


# -------------------- CIoU + IoU-Aware Focal Loss -------------------- #
def compute_ciou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor, eps=1e-7):
    px1 = pred_boxes[:, 0] - 0.5 * pred_boxes[:, 2]
    py1 = pred_boxes[:, 1] - 0.5 * pred_boxes[:, 3]
    px2 = pred_boxes[:, 0] + 0.5 * pred_boxes[:, 2]
    py2 = pred_boxes[:, 1] + 0.5 * pred_boxes[:, 3]

    tx1 = target_boxes[:, 0] - 0.5 * target_boxes[:, 2]
    ty1 = target_boxes[:, 1] - 0.5 * target_boxes[:, 3]
    tx2 = target_boxes[:, 0] + 0.5 * target_boxes[:, 2]
    ty2 = target_boxes[:, 1] + 0.5 * target_boxes[:, 3]

    ix1, iy1 = torch.maximum(px1, tx1), torch.maximum(py1, ty1)
    ix2, iy2 = torch.minimum(px2, tx2), torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)

    area_p = (pred_boxes[:, 2] * pred_boxes[:, 3]).clamp(min=eps)
    area_t = (target_boxes[:, 2] * target_boxes[:, 3]).clamp(min=eps)
    union = area_p + area_t - inter + eps
    iou = inter / union

    cx_min, cy_min = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    cx_max, cy_max = torch.maximum(px2, tx2), torch.maximum(py2, ty2)
    c2 = (cx_max - cx_min) ** 2 + (cy_max - cy_min) ** 2 + eps
    rho2 = (pred_boxes[:, 0] - target_boxes[:, 0]) ** 2 + (pred_boxes[:, 1] - target_boxes[:, 1]) ** 2

    v = (4.0 / (math.pi ** 2)) * (torch.atan(target_boxes[:, 2] / (target_boxes[:, 3] + eps)) -
                                  torch.atan(pred_boxes[:, 2] / (pred_boxes[:, 3] + eps))) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    ciou = iou - (rho2 / c2 + alpha * v)
    return ciou, iou


class YOLOMicroLoss(nn.Module):
    def __init__(self):
        super().__init__()
        gx = torch.arange(GRID_W, dtype=torch.float32).view(1, 1, GRID_W).expand(1, GRID_H, GRID_W)
        gy = torch.arange(GRID_H, dtype=torch.float32).view(1, GRID_H, 1).expand(1, GRID_H, GRID_W)
        self.register_buffer("gx", gx)
        self.register_buffer("gy", gy)
        self.ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.04)

    def forward(self, pred: torch.Tensor, tgt_mask: torch.Tensor, tgt_box: torch.Tensor, tgt_cls: torch.Tensor, tgt_wt: torch.Tensor):
        p = pred.permute(0, 2, 3, 1).contiguous()
        obj_logit = p[..., 0]
        tx_sig = torch.sigmoid(p[..., 1])
        ty_sig = torch.sigmoid(p[..., 2])
        w_sig = torch.sigmoid(p[..., 3])
        h_sig = torch.sigmoid(p[..., 4])
        cls_logits = p[..., 5:]

        cx_pred = (tx_sig + self.gx) / GRID_W
        cy_pred = (ty_sig + self.gy) / GRID_H
        pred_boxes = torch.stack([cx_pred, cy_pred, w_sig, h_sig], dim=-1)

        pos_mask = tgt_mask
        neg_mask = ~tgt_mask
        n_pos = max(1, int(pos_mask.sum().item()))

        if pos_mask.any():
            pb = pred_boxes[pos_mask]
            tb = tgt_box[pos_mask]
            pw = tgt_wt[pos_mask]
            ciou, iou = compute_ciou(pb, tb)
            loss_box = ((1.0 - ciou) * pw).sum() / n_pos
            loss_l1 = (nn.functional.smooth_l1_loss(pb, tb, beta=0.05, reduction="none").sum(dim=-1) * pw).sum() / n_pos
            loss_cls = (self.ce(cls_logits[pos_mask], tgt_cls[pos_mask]) * pw).sum() / n_pos
            with torch.no_grad():
                pos_obj_tgt = iou.clamp(min=0.75, max=1.0)
            loss_pos_obj = (nn.functional.binary_cross_entropy_with_logits(
                obj_logit[pos_mask], pos_obj_tgt, reduction="none") * pw).sum() / n_pos
        else:
            loss_box = pred.sum() * 0.0
            loss_l1 = pred.sum() * 0.0
            loss_cls = pred.sum() * 0.0
            loss_pos_obj = pred.sum() * 0.0

        neg_logits = obj_logit[neg_mask]
        neg_probs = torch.sigmoid(neg_logits)
        neg_bce = nn.functional.binary_cross_entropy_with_logits(
            neg_logits, torch.zeros_like(neg_logits), reduction="none"
        )
        neg_focal = (neg_probs ** 2.0) * neg_bce * tgt_wt[neg_mask]
        loss_neg_obj = neg_focal.sum() / max(n_pos, pred.shape[0] * 4)
        loss_reg = 1e-4 * (nn.functional.relu(p.abs() - 8.0) ** 2).mean()

        # RECALL-FIRST LOSS WEIGHTING: boost positive objectness (2.8x) vs negative penalty (1.5x)
        total = 2.4 * loss_box + 0.6 * loss_l1 + 1.5 * loss_cls + 2.8 * loss_pos_obj + 1.5 * loss_neg_obj + loss_reg
        return total, {
            "box": float(loss_box.detach()),
            "cls": float(loss_cls.detach()),
            "pobj": float(loss_pos_obj.detach()),
            "nobj": float(loss_neg_obj.detach()),
        }


# -------------------- DECODING & METRICS -------------------- #
def decode_grid_numpy(out_hwc: np.ndarray, conf_thresh=0.30, nms_iou=0.50, max_dets=32):
    H, W, C = out_hwc.shape
    obj = 1.0 / (1.0 + np.exp(-np.clip(out_hwc[..., 0], -30.0, 30.0)))
    c_logits = out_hwc[..., 5:]
    c_max = c_logits.max(axis=-1, keepdims=True)
    e = np.exp(np.clip(c_logits - c_max, -30.0, 0.0))
    probs = e / e.sum(axis=-1, keepdims=True)
    cls_ids = probs.argmax(axis=-1)
    scores = obj * probs.max(axis=-1)

    ys, xs = np.where(scores >= conf_thresh)
    if len(ys) == 0:
        return []

    tx = 1.0 / (1.0 + np.exp(-np.clip(out_hwc[ys, xs, 1], -30.0, 30.0)))
    ty = 1.0 / (1.0 + np.exp(-np.clip(out_hwc[ys, xs, 2], -30.0, 30.0)))
    bw = 1.0 / (1.0 + np.exp(-np.clip(out_hwc[ys, xs, 3], -30.0, 30.0)))
    bh = 1.0 / (1.0 + np.exp(-np.clip(out_hwc[ys, xs, 4], -30.0, 30.0)))
    cx, cy = (tx + xs) / W, (ty + ys) / H
    sc, cl = scores[ys, xs], cls_ids[ys, xs]

    dets = []
    for k in range(NUM_CLASSES):
        m = (cl == k)
        if not m.any():
            continue
        order = np.argsort(-sc[m])
        idxs = np.where(m)[0][order]
        keep = []
        while len(idxs) > 0:
            i = idxs[0]
            keep.append((int(k), float(sc[i]), float(cx[i]), float(cy[i]), float(bw[i]), float(bh[i])))
            if len(idxs) == 1:
                break
            rest = idxs[1:]
            ax1, ay1, ax2, ay2 = cx[i] - bw[i] / 2, cy[i] - bh[i] / 2, cx[i] + bw[i] / 2, cy[i] + bh[i] / 2
            bx1, by1, bx2, by2 = cx[rest] - bw[rest] / 2, cy[rest] - bh[rest] / 2, cx[rest] + bw[rest] / 2, cy[rest] + bh[rest] / 2
            ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
            ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            union = bw[i] * bh[i] + bw[rest] * bh[rest] - inter + 1e-9
            idxs = rest[(inter / union) <= nms_iou]
        dets.extend(keep)

    dets.sort(key=lambda d: -d[1])
    return dets[:max_dets]


def box_iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def evaluate_predictions(all_preds, all_gts, conf_thresh=0.35, iou_thresh=0.50):
    tp_at_th, fp_at_th, total_gt = 0, 0, 0
    neg_imgs, neg_fp_imgs = 0, 0
    cls_recs = defaultdict(list)
    cls_gt_cnt = defaultdict(int)

    for preds, gts in zip(all_preds, all_gts):
        total_gt += len(gts)
        for g in gts:
            cls_gt_cnt[int(g[0])] += 1

        p_th = [d for d in preds if d[1] >= conf_thresh]
        if len(gts) == 0:
            neg_imgs += 1
            if len(p_th) > 0:
                neg_fp_imgs += 1
            fp_at_th += len(p_th)

        for c in range(NUM_CLASSES):
            c_gts = [g[1:5] for g in gts if int(g[0]) == c]
            c_preds = [d for d in preds if d[0] == c]
            matched_ap, matched_th = set(), set()
            for _, sc, cx, cy, bw, bh in sorted(c_preds, key=lambda x: -x[1]):
                best_iou, best_gi = 0.0, -1
                for gi, gb in enumerate(c_gts):
                    if gi in matched_ap:
                        continue
                    v = box_iou_xywh((cx, cy, bw, bh), gb)
                    if v > best_iou:
                        best_iou, best_gi = v, gi
                is_tp = best_iou >= iou_thresh and best_gi >= 0
                if is_tp:
                    matched_ap.add(best_gi)
                cls_recs[c].append((sc, 1 if is_tp else 0))

                if sc >= conf_thresh and len(gts) > 0:
                    best_i2, best_g2 = 0.0, -1
                    for gi, gb in enumerate(c_gts):
                        if gi in matched_th:
                            continue
                        v = box_iou_xywh((cx, cy, bw, bh), gb)
                        if v > best_i2:
                            best_i2, best_g2 = v, gi
                    if best_i2 >= iou_thresh and best_g2 >= 0:
                        matched_th.add(best_g2)
                        tp_at_th += 1
                    else:
                        fp_at_th += 1

    aps, per_cls_ap = [], {}
    for c in range(NUM_CLASSES):
        n_g = cls_gt_cnt[c]
        if n_g == 0:
            continue
        recs = sorted(cls_recs[c], key=lambda x: -x[0])
        if not recs:
            aps.append(0.0)
            per_cls_ap[CLASSES[c]] = 0.0
            continue
        tps = np.cumsum([r[1] for r in recs], dtype=np.float64)
        fps = np.cumsum([1 - r[1] for r in recs], dtype=np.float64)
        rec, prec = tps / n_g, tps / np.maximum(tps + fps, 1e-9)
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([1.0], prec, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        aps.append(ap)
        per_cls_ap[CLASSES[c]] = round(ap, 4)

    P = tp_at_th / max(1, tp_at_th + fp_at_th)
    R = tp_at_th / max(1, total_gt)
    F1 = 2 * P * R / max(1e-9, P + R)
    return {
        "mAP50": round(float(np.mean(aps)) if aps else 0.0, 4),
        "P": round(P, 4),
        "R": round(R, 4),
        "F1": round(F1, 4),
        "hard_neg_fp_rate": round(neg_fp_imgs / max(1, neg_imgs), 4) if neg_imgs else None,
        "per_cls_ap": per_cls_ap,
    }


@torch.no_grad()
def eval_pytorch(model, loader, gpu_aug, device, conf_thresh=0.35):
    was_train = model.training
    model.eval()
    all_preds, all_gts = [], []
    for imgs_u8, _, _, _, _, raw_boxes in loader:
        imgs = gpu_aug(imgs_u8.to(device, non_blocking=True), augment=False)
        out = model(imgs).permute(0, 2, 3, 1).cpu().numpy()
        for b in range(out.shape[0]):
            all_preds.append(decode_grid_numpy(out[b], conf_thresh=0.05, nms_iou=0.50))
            all_gts.append(raw_boxes[b])
    if was_train:
        model.train()
    return evaluate_predictions(all_preds, all_gts, conf_thresh=conf_thresh)


def eval_tflite_int8(tflite_bytes: bytes, loader, conf_grid=(0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35)):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    assert in_det["dtype"] == np.int8 and out_det["dtype"] == np.int8

    all_preds, all_gts = [], []
    for imgs_u8, _, _, _, _, raw_boxes in loader:
        arr_rgb01 = imgs_u8.numpy()[..., [2, 1, 0]].astype(np.float32) * (1.0 / 255.0)
        for b in range(arr_rgb01.shape[0]):
            q_in = np.clip(np.round(arr_rgb01[b:b + 1] / in_scale + in_zp), -128, 127).astype(np.int8)
            interp.set_tensor(in_det["index"], q_in)
            interp.invoke()
            q_out = interp.get_tensor(out_det["index"])[0]
            f_out = (q_out.astype(np.float32) - out_zp) * out_scale
            all_preds.append(decode_grid_numpy(f_out, conf_thresh=0.05, nms_iou=0.50))
            all_gts.append(raw_boxes[b])

    return {f"{th:.2f}": evaluate_predictions(all_preds, all_gts, conf_thresh=th) for th in conf_grid}


def build_datasets():
    btc_tr_names = [x.strip() for x in (BTC_SPLITS / "train.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    btc_va_names = [x.strip() for x in (BTC_SPLITS / "val.txt").read_text(encoding="utf-8").splitlines() if x.strip()]

    btc_tr = [(BTC_DATA / "train" / "images" / n, BTC_DATA / "train" / "labels" / f"{Path(n).stem}.txt", False, 1.0, False)
              for n in btc_tr_names]
    btc_va = [(BTC_DATA / "train" / "images" / n, BTC_DATA / "train" / "labels" / f"{Path(n).stem}.txt", False, 1.0, False)
              for n in btc_va_names]

    tta_tr = []
    for p in sorted((BTC_DATA / "test" / "images").glob("*")):
        lp = TTA_LBL_DIR / f"{p.stem}.txt"
        if lp.exists():
            tta_tr.append((p, lp, True, 0.80, False))

    ext_tr_names = [x.strip() for x in (EXT_DIR / "train_ext.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    ext_va_names = [x.strip() for x in (EXT_DIR / "val_ext.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    ext_tr = [(EXT_DIR / "images" / n, EXT_DIR / "labels" / f"{Path(n).stem}.txt", False, 1.35, True) for n in ext_tr_names]
    ext_va = [(EXT_DIR / "images" / n, EXT_DIR / "labels" / f"{Path(n).stem}.txt", False, 1.0, True) for n in ext_va_names]

    # Include OV7670-noisy multi-object BTC scenes (strictly excluding any val_btc stems to avoid leakage)
    btc_va_stems = {Path(n).stem for n in btc_va_names}
    ov_btc_tr = []
    if (OV_BTC_DIR / "images").exists():
        for p in sorted((OV_BTC_DIR / "images").glob("*.jpg")):
            base_stem = p.stem.removesuffix("_ov7670")
            if base_stem in btc_va_stems:
                continue
            lp = OV_BTC_DIR / "labels" / f"{p.stem}.txt"
            if lp.exists():
                ov_btc_tr.append((p, lp, False, 1.15, True))

    train_samples = btc_tr + tta_tr + (ext_tr * 20) + (ov_btc_tr * 3)
    print(f"Dataset sizes -> BTC_tr: {len(btc_tr)}, BTC_TTA: {len(tta_tr)}, EXT_tr(x20): {len(ext_tr)*20} ({len(ext_tr)} unique), "
          f"OV7670_BTC(x3): {len(ov_btc_tr)*3} ({len(ov_btc_tr)} unique) | Val_BTC: {len(btc_va)}, Val_EXT: {len(ext_va)}", flush=True)
    return train_samples, btc_tr, tta_tr, ext_tr, btc_va, ext_va


def render_real_cam_vis(tflite_bytes: bytes, conf_thresh: float):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    vis_dir = ART_DIR / "vis_real_cam"
    vis_dir.mkdir(parents=True, exist_ok=True)
    colors = [(0,0,255), (0,200,0), (255,0,0), (0,165,255), (255,0,255), (255,255,0), (0,255,255)]
    results = {}

    for p in sorted((REPO_DIR / "assets").glob("camera_*.jpg")):
        im = read_bgr(p)
        rgb01 = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        q_in = np.clip(np.round(rgb01[None] / in_scale + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        f_out = (interp.get_tensor(out_det["index"])[0].astype(np.float32) - out_zp) * out_scale
        dets = decode_grid_numpy(f_out, conf_thresh=conf_thresh, nms_iou=0.50)

        vis = im.copy()
        det_list = []
        for cls_id, sc, cx, cy, bw, bh in dets:
            x1, y1 = int((cx - bw / 2) * IMG_W), int((cy - bh / 2) * IMG_H)
            x2, y2 = int((cx + bw / 2) * IMG_W), int((cy + bh / 2) * IMG_H)
            cv2.rectangle(vis, (x1, y1), (x2, y2), colors[cls_id], 2)
            cv2.putText(vis, f"{CLASSES[cls_id]}:{sc:.2f}", (max(2, x1), max(14, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[cls_id], 1, cv2.LINE_AA)
            det_list.append({"cls": CLASSES[cls_id], "score": round(sc, 3), "box": [round(cx, 3), round(cy, 3), round(bw, 3), round(bh, 3)]})
        cv2.imwrite((vis_dir / p.name).as_posix(), vis)
        results[p.name] = det_list
    return results


def main():
    set_seed(2026)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training YOLOMicroESP32 v5 (Threaded Prefetch + GPU OV7670 + Cross-Scale) on {device}...", flush=True)

    train_samples, btc_tr, tta_tr, ext_tr, btc_va, ext_va = build_datasets()

    ds_train = EdgeDetDataset(train_samples, augment=True, mosaic_prob=0.32, mild_aug=False)
    ds_btc_val_clean = EdgeDetDataset(btc_va, augment=False, mosaic_prob=0.0, deterministic_ov7670=False, preload_val=True)
    ds_btc_val_ov = EdgeDetDataset(btc_va, augment=False, mosaic_prob=0.0, deterministic_ov7670=True, preload_val=True)
    ds_ext_val = EdgeDetDataset(ext_va, augment=False, mosaic_prob=0.0, deterministic_ov7670=False, preload_val=True)

    dl_train = ThreadedBatchLoader(ds_train, batch_size=64, shuffle=True, drop_last=True, num_threads=4)
    dl_btc_clean = ThreadedBatchLoader(ds_btc_val_clean, batch_size=64, shuffle=False, num_threads=1)
    dl_btc_ov = ThreadedBatchLoader(ds_btc_val_ov, batch_size=64, shuffle=False, num_threads=1)
    dl_ext_val = ThreadedBatchLoader(ds_ext_val, batch_size=64, shuffle=False, num_threads=1)

    # ---------------- STAGE 1: SELECTIVE PRETRAINED FP32 TRAINING ---------------- #
    model = YOLOMicroESP32(num_classes=NUM_CLASSES).to(device)
    model.load_selective_imagenet_mv2()
    with torch.no_grad():
        nn.init.constant_(model.head.bias[3:5], -1.1)
    gpu_aug = GPUOV7670Augmentor().to(device)
    criterion = YOLOMicroLoss().to(device)

    backbone_params, head_params = [], []
    for n, p in model.named_parameters():
        if any(n.startswith(k) for k in ("stem.", "b1.", "b2.", "b3.", "b4.", "b5.", "b6.", "b7.", "b8.", "b9.")):
            backbone_params.append(p)
        else:
            head_params.append(p)

    EPOCHS_S1 = 60
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 8e-4},
        {"params": head_params, "lr": 2.2e-3},
    ], weight_decay=2e-4)

    def lr_lambda_s1(ep):
        if ep < 3:
            return (ep + 1) / 3.0
        t = (ep - 3) / max(1, EPOCHS_S1 - 3)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_s1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_s1_score = -1.0
    patience_s1 = 0
    s1_ckpt = ART_DIR / "stage1_fp32_best.pt"
    t0 = time.time()

    print(f"\n=== STAGE 1: FP32 TRAINING ({EPOCHS_S1} epochs, Multi-Candidate + Recall Loss + EarlyStopping) ===", flush=True)
    for ep in range(EPOCHS_S1):
        ds_train.mosaic_prob = 0.32 if ep < (EPOCHS_S1 - 15) else 0.0
        ds_train.mild_aug = (ep >= (EPOCHS_S1 - 10))

        model.train()
        loss_acc = defaultdict(float)
        steps = 0
        for imgs_u8, masks, boxes, clss, wts, _ in dl_train:
            imgs = gpu_aug(imgs_u8.to(device, non_blocking=True), augment=True, mild=ds_train.mild_aug)
            masks = masks.to(device, non_blocking=True)
            boxes = boxes.to(device, non_blocking=True)
            clss = clss.to(device, non_blocking=True)
            wts = wts.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(imgs)
            loss, stats = criterion(pred.float(), masks, boxes, clss, wts)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
            scaler.step(optimizer)
            scaler.update()

            for k, v in stats.items():
                loss_acc[k] += v
            loss_acc["tot"] += float(loss.detach())
            steps += 1

        scheduler.step()

        if (ep + 1) % 2 == 0 or ep >= (EPOCHS_S1 - 15) or ep == 0:
            m_ov = eval_pytorch(model, dl_btc_ov, gpu_aug, device, conf_thresh=0.22)
            m_ext = eval_pytorch(model, dl_ext_val, gpu_aug, device, conf_thresh=0.22)
            score = 0.45 * m_ov["F1"] + 0.35 * m_ext["F1"] + 0.20 * m_ov["R"]
            dt = time.time() - t0
            print(f"[S1 Ep {ep+1:02d}/{EPOCHS_S1}] loss={loss_acc['tot']/steps:.3f} (box={loss_acc['box']/steps:.3f}, "
                  f"cls={loss_acc['cls']/steps:.3f}, pobj={loss_acc['pobj']/steps:.3f}, nobj={loss_acc['nobj']/steps:.3f}) | "
                  f"BTC_OV mAP50={m_ov['mAP50']:.4f} P={m_ov['P']:.3f} R={m_ov['R']:.3f} F1={m_ov['F1']:.3f} | "
                  f"EXT_val mAP50={m_ext['mAP50']:.4f} P={m_ext['P']:.3f} R={m_ext['R']:.3f} F1={m_ext['F1']:.3f} [{dt:.0f}s]", flush=True)
            if score > best_s1_score:
                best_s1_score = score
                patience_s1 = 0
                torch.save({"model": model.state_dict(), "ep": ep + 1, "m_ov": m_ov, "m_ext": m_ext, "score": score}, s1_ckpt)
            else:
                patience_s1 += 1
                if ep >= 35 and patience_s1 >= 14:
                    print(f"[EarlyStopping] Stage 1 F1/Recall score plateaued for {patience_s1} evals. Early stopping at epoch {ep+1}.", flush=True)
                    break
        else:
            dt = time.time() - t0
            print(f"[S1 Ep {ep+1:02d}/{EPOCHS_S1}] loss={loss_acc['tot']/steps:.3f} [{dt:.0f}s]", flush=True)

    ckpt1 = torch.load(s1_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt1["model"])
    m_btc_clean_s1 = eval_pytorch(model.to(device), dl_btc_clean, gpu_aug, device, conf_thresh=0.22)
    print(f"\n[STAGE 1 BEST @ Ep {ckpt1['ep']}] BTC_Clean F1={m_btc_clean_s1['F1']:.4f} (R={m_btc_clean_s1['R']:.3f}, P={m_btc_clean_s1['P']:.3f}) "
          f"| BTC_OV F1={ckpt1['m_ov']['F1']:.4f} | EXT_val F1={ckpt1['m_ext']['F1']:.4f}", flush=True)

    # ---------------- STAGE 2: FUSE CONV+BN & FAKEQUANTIZE QAT ---------------- #
    EPOCHS_QAT = 20
    print(f"\n=== STAGE 2: CONV+BN FUSION + FAKEQUANTIZE QAT ({EPOCHS_QAT} epochs) ===", flush=True)
    del optimizer, scheduler, scaler
    model_cpu = model.cpu()
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    fused_qat = FusedYOLOMicroQAT(model_cpu, enable_qat=True).to(device)
    del model_cpu
    ds_train.mosaic_prob = 0.0
    ds_train.mild_aug = True

    fused_qat.train()
    with torch.no_grad():
        for i, (imgs_u8, *_rest) in enumerate(dl_train):
            imgs = gpu_aug(imgs_u8.to(device, non_blocking=True), augment=True, mild=True)
            fused_qat(imgs)
            if i >= 15:
                break

    opt_qat = torch.optim.AdamW(fused_qat.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sch_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=EPOCHS_QAT, eta_min=1e-5)

    best_qat_score = -1.0
    patience_qat = 0
    qat_ckpt = ART_DIR / "qat_fused_best.pt"
    from torch.ao.quantization import disable_observer, enable_observer

    for ep in range(EPOCHS_QAT):
        if ep == EPOCHS_QAT - 5:
            fused_qat.apply(disable_observer)
            print("[QAT] Froze FakeQuantize observers for final 5 settling epochs.", flush=True)

        fused_qat.train()
        loss_acc = 0.0
        steps = 0
        for imgs_u8, masks, boxes, clss, wts, _ in dl_train:
            imgs = gpu_aug(imgs_u8.to(device, non_blocking=True), augment=True, mild=True)
            masks = masks.to(device, non_blocking=True)
            boxes = boxes.to(device, non_blocking=True)
            clss = clss.to(device, non_blocking=True)
            wts = wts.to(device, non_blocking=True)

            opt_qat.zero_grad(set_to_none=True)
            pred = fused_qat(imgs)
            loss, _ = criterion(pred, masks, boxes, clss, wts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fused_qat.parameters(), 5.0)
            opt_qat.step()
            loss_acc += float(loss.detach())
            steps += 1

        sch_qat.step()
        fused_qat.apply(disable_observer)
        m_ov = eval_pytorch(fused_qat, dl_btc_ov, gpu_aug, device, conf_thresh=0.22)
        m_ext = eval_pytorch(fused_qat, dl_ext_val, gpu_aug, device, conf_thresh=0.22)
        if ep < EPOCHS_QAT - 5:
            fused_qat.apply(enable_observer)

        score = 0.45 * m_ov["F1"] + 0.35 * m_ext["F1"] + 0.20 * m_ov["R"]
        dt = time.time() - t0
        print(f"[QAT Ep {ep+1:02d}/{EPOCHS_QAT}] loss={loss_acc/steps:.3f} | "
              f"BTC_OV mAP50={m_ov['mAP50']:.4f} P={m_ov['P']:.3f} R={m_ov['R']:.3f} F1={m_ov['F1']:.3f} | "
              f"EXT_val mAP50={m_ext['mAP50']:.4f} P={m_ext['P']:.3f} R={m_ext['R']:.3f} F1={m_ext['F1']:.3f} [{dt:.0f}s]", flush=True)
        if score > best_qat_score:
            best_qat_score = score
            patience_qat = 0
            torch.save({"model": fused_qat.state_dict(), "ep": ep + 1, "m_ov": m_ov, "m_ext": m_ext, "score": score}, qat_ckpt)
        else:
            patience_qat += 1
            if ep >= 12 and patience_qat >= 6:
                print(f"[EarlyStopping] Stage 2 QAT F1/Recall plateaued for {patience_qat} epochs. Early stopping at epoch {ep+1}.", flush=True)
                break

    ckpt2 = torch.load(qat_ckpt, map_location="cpu", weights_only=False)
    fused_qat.load_state_dict(ckpt2["model"])
    fused_cpu = fused_qat.cpu().eval()
    del fused_qat, opt_qat, sch_qat, dl_train
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- REPRESENTATIVE DATASET -> INT8 TFLITE EXPORT ---------------- #
    print("\nBuilding 400-image stratified OV7670 Representative Dataset for TFLite INT8 calibration...", flush=True)
    rep_pool = btc_tr[:180] + tta_tr[:110] + ext_tr
    rng_rep = np.random.default_rng(77)
    rng_rep.shuffle(rep_pool)
    rep_imgs = []
    for p, *_ in rep_pool[:400]:
        im = read_bgr(p)
        if rng_rep.random() < 0.70:
            im = simulate_ov7670_bgr_cpu(im, rng_rep, mild=True)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rep_imgs.append(rgb)

    tflite_path = ART_DIR / "det_model_int8.tflite"
    tflite_bytes = export_fused_to_keras_and_tflite(fused_cpu, rep_imgs, tflite_path, verify_parity=True)
    export_to_c_arrays(tflite_bytes, ART_DIR, name="det_model")

    # ---------------- EXACT INT8 EVALUATION & THRESHOLD SWEEP ---------------- #
    print("\n=== VERIFYING PURE TFLITE INT8 ACCURACY vs STAGE 1/2 & ESP32-S3 SIMULATOR ===", flush=True)
    sweep_ov = eval_tflite_int8(tflite_bytes, dl_btc_ov)
    sweep_clean = eval_tflite_int8(tflite_bytes, dl_btc_clean)
    sweep_ext = eval_tflite_int8(tflite_bytes, dl_ext_val)

    print("BTC_OV7670_VAL INT8 Sweep:", json.dumps(sweep_ov, indent=2), flush=True)
    print("EXT_VAL        INT8 Sweep:", json.dumps(sweep_ext, indent=2), flush=True)

    best_th, best_th_score = 0.22, -1.0
    for th_s in ["0.15", "0.18", "0.20", "0.22", "0.25", "0.28", "0.30", "0.35"]:
        if th_s not in sweep_ov or th_s not in sweep_ext:
            continue
        eo, ee = sweep_ov[th_s], sweep_ext[th_s]
        # Recall-first scoring: 45% F1 + 35% Recall + 20% Ext Recall
        comb = 0.45 * eo["F1"] + 0.35 * eo["R"] + 0.20 * ee["R"]
        if comb > best_th_score:
            best_th_score = comb
            best_th = float(th_s)

    from esp32_simulator import simulate_tflite_esp32s3
    sim = simulate_tflite_esp32s3(tflite_bytes, include_intent_ms=2.0, verbose=True)
    real_cam = render_real_cam_vis(tflite_bytes, conf_thresh=best_th)
    print(f"\n[SELECTED OPTIMAL CONF_THRESH = {best_th}] Real OV7670 assets detections:", json.dumps(real_cam, indent=2), flush=True)

    report = {
        "stage1_best": {"ep": ckpt1["ep"], "btc_clean": m_btc_clean_s1, "btc_ov": ckpt1["m_ov"], "ext_val": ckpt1["m_ext"]},
        "stage2_qat_best": {"ep": ckpt2["ep"], "btc_ov": ckpt2["m_ov"], "ext_val": ckpt2["m_ext"]},
        "int8_sweep_btc_clean": sweep_clean,
        "int8_sweep_btc_ov": sweep_ov,
        "int8_sweep_ext": sweep_ext,
        "recommended_conf_thresh": best_th,
        "esp32_sim": sim,
        "real_ov7670_assets_preds": real_cam,
    }
    (ART_DIR / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Report saved -> {ART_DIR / 'eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
