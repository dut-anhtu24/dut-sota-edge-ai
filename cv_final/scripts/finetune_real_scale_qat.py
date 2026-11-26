"""
Domain & Scale-Gap Fine-Tuning + QAT Pipeline (Warm-started from Stage 1 92.9% checkpoint).
Targets real-world OV7670 desk camera geometry:
- Medium-to-large objects (0.25-0.85 width) via BTC Aggressive Zoom-In (0.28-0.60x) & full-scale EXT (x34).
- Arbitrary desktop object orientations (+-42 deg yaw rotation + hflip + perspective shift) so lying/diagonal
  phones, books, bottles, mice, boxes match real OV7670 camera poses (assets/camera_phone.jpg, etc.).
- Refines Conv+BN fused weights under FakeQuantize QAT (10 ep) -> TFLite INT8 -> ESP32-S3 simulator.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gc
import json
import math
import time
import random
from pathlib import Path
from collections import defaultdict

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
from train_yolo_micro import (
    ART_DIR, REPO_DIR, CLASSES, NUM_CLASSES, IMG_W, IMG_H, GRID_W, GRID_H,
    set_seed, read_bgr, read_labels, simulate_ov7670_bgr_cpu, GPUOV7670Augmentor,
    EdgeDetDataset, ThreadedBatchLoader, YOLOMicroLoss, eval_pytorch, eval_tflite_int8,
    build_datasets, render_real_cam_vis, scale_down_onto_tabletop, get_rng
)


def aggressive_zoom_btc(im: np.ndarray, boxes: list, rng: np.random.Generator):
    """Zoom into a 28-62% subwindow around a BTC object so 0.11 renders become 0.25-0.65 camera objects."""
    if not boxes:
        return im, boxes
    _, cx0, cy0, _, _, _ = boxes[int(rng.integers(0, len(boxes)))]
    frac = float(rng.uniform(0.28, 0.62))
    cw, ch = max(64, int(IMG_W * frac)), max(48, int(IMG_H * frac))
    x1_min = max(0, int(cx0 * IMG_W - cw + 14))
    x1_max = min(IMG_W - cw, int(cx0 * IMG_W - 14))
    y1_min = max(0, int(cy0 * IMG_H - ch + 14))
    y1_max = min(IMG_H - ch, int(cy0 * IMG_H - 14))
    if x1_max < x1_min or y1_max < y1_min:
        return im, boxes
    rx1 = int(rng.integers(x1_min, x1_max + 1))
    ry1 = int(rng.integers(y1_min, y1_max + 1))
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


def rotate_scale_flip(im: np.ndarray, boxes: list, rng: np.random.Generator, mild=False):
    if rng.random() < 0.5:
        im = np.ascontiguousarray(im[:, ::-1])
        boxes = [[c, 1.0 - cx, cy, bw, bh, wt] for c, cx, cy, bw, bh, wt in boxes]

    # Arbitrary in-plane tabletop yaw rotation (+-42 deg) + mild scale/shift
    if rng.random() < (0.45 if mild else 0.65):
        h, w = IMG_H, IMG_W
        angle = float(rng.uniform(-22.0, 22.0)) if mild else float(rng.uniform(-44.0, 44.0))
        sc = float(rng.uniform(0.85 if mild else 0.72, 1.08 if mild else 1.15))
        tx = float(rng.uniform(-0.06, 0.06)) * w
        ty = float(rng.uniform(-0.06, 0.06)) * h
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, sc)
        M[0, 2] += tx
        M[1, 2] += ty
        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        rad = math.radians(abs(angle))
        tight_k = 1.0 - 0.16 * abs(math.sin(2.0 * rad))
        new_boxes = []
        for c, cx, cy, bw, bh, wt in boxes:
            x1, y1 = (cx - bw * 0.5) * w, (cy - bh * 0.5) * h
            x2, y2 = (cx + bw * 0.5) * w, (cy + bh * 0.5) * h
            corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float32)
            rc = corners @ M.T
            rx1, ry1 = float(rc[:, 0].min()), float(rc[:, 1].min())
            rx2, ry2 = float(rc[:, 0].max()), float(rc[:, 1].max())
            rcx, rcy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
            rw, rh = (rx2 - rx1) * tight_k, (ry2 - ry1) * tight_k
            fx1, fy1 = max(0.0, rcx - rw * 0.5), max(0.0, rcy - rh * 0.5)
            fx2, fy2 = min(float(w), rcx + rw * 0.5), min(float(h), rcy + rh * 0.5)
            nw, nh = fx2 - fx1, fy2 - fy1
            if nw > 6.0 and nh > 6.0 and (nw * nh) >= 0.30 * max(1.0, rw * rh):
                new_boxes.append([c, ((fx1 + fx2) * 0.5) / w, ((fy1 + fy2) * 0.5) / h, nw / w, nh / h, wt])
        boxes = new_boxes
    return im, boxes


class RealScaleDetDataset(EdgeDetDataset):
    """Subclass overriding get_sample for full-scale EXT + aggressive BTC Zoom-In + tabletop Rotation."""
    def get_sample(self, idx):
        rng = get_rng()
        if self.augment:
            im = self._get_bgr(idx).copy()
            boxes = self.all_boxes[idx]
            img_w = self.samples[idx][3]
            is_ext = self.samples[idx][4]
            if (not is_ext) and boxes and rng.random() < (0.35 if self.mild_aug else 0.58):
                im, boxes = aggressive_zoom_btc(im, boxes, rng)
            elif is_ext and boxes and rng.random() < (0.18 if self.mild_aug else 0.28):
                im, boxes = scale_down_onto_tabletop(im, boxes, self.hard_bgs, rng)
            im, boxes = rotate_scale_flip(im, boxes, rng, mild=self.mild_aug)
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
            if max(bw, bh) >= 0.22:
                large_centers.append((ix, iy))

        for ix, iy in large_centers:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = ix + dx, iy + dy
                    if 0 <= nx < GRID_W and 0 <= ny < GRID_H and not tgt_mask[ny, nx]:
                        tgt_wt[ny, nx] = min(float(tgt_wt[ny, nx]), 0.10)

        return np.ascontiguousarray(im), tgt_mask, tgt_box, tgt_cls, tgt_wt, boxes


def main():
    set_seed(2027)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Real-Scale + Diagonal Rotation Fine-Tune + QAT on {device}...", flush=True)

    _, btc_tr, tta_tr, ext_tr, btc_va, ext_va = build_datasets()
    # Boost EXT ratio to ~38% real domain (keep full BTC coverage by cycling subsets or using 4000+1600+3842)
    train_samples = btc_tr + tta_tr[:1600] + (ext_tr * 32)
    print(f"Finetune Mix -> BTC_tr: {len(btc_tr)}, TTA: 1600, EXT_tr(x32): {len(ext_tr)*32} ({len(ext_tr)} unique) | "
          f"Total/ep: {len(train_samples)}", flush=True)

    ds_train = RealScaleDetDataset(train_samples, augment=True, mosaic_prob=0.0, mild_aug=False)
    ds_btc_val_clean = EdgeDetDataset(btc_va, augment=False, mosaic_prob=0.0, deterministic_ov7670=False, preload_val=True)
    ds_btc_val_ov = EdgeDetDataset(btc_va, augment=False, mosaic_prob=0.0, deterministic_ov7670=True, preload_val=True)
    ds_ext_val = EdgeDetDataset(ext_va, augment=False, mosaic_prob=0.0, deterministic_ov7670=False, preload_val=True)

    dl_train = ThreadedBatchLoader(ds_train, batch_size=64, shuffle=True, drop_last=True, num_threads=4)
    dl_btc_clean = ThreadedBatchLoader(ds_btc_val_clean, batch_size=64, shuffle=False, num_threads=1)
    dl_btc_ov = ThreadedBatchLoader(ds_btc_val_ov, batch_size=64, shuffle=False, num_threads=1)
    dl_ext_val = ThreadedBatchLoader(ds_ext_val, batch_size=64, shuffle=False, num_threads=1)

    model = YOLOMicroESP32(num_classes=NUM_CLASSES).to(device)
    s1_ckpt = ART_DIR / "stage1_fp32_best.pt"
    ckpt_prev = torch.load(s1_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt_prev["model"])
    print(f"[WARM START] Loaded Stage 1 best Ep {ckpt_prev['ep']} (BTC_OV={ckpt_prev['m_ov']['mAP50']:.4f}, "
          f"EXT_val={ckpt_prev['m_ext']['mAP50']:.4f})", flush=True)

    gpu_aug = GPUOV7670Augmentor().to(device)
    criterion = YOLOMicroLoss().to(device)

    backbone_params, head_params = [], []
    for n, p in model.named_parameters():
        if any(n.startswith(k) for k in ("stem.", "b1.", "b2.", "b3.", "b4.", "b5.", "b6.", "b7.", "b8.", "b9.")):
            backbone_params.append(p)
        else:
            head_params.append(p)

    EPOCHS_FT = 14
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 2.5e-4},
        {"params": head_params, "lr": 6.5e-4},
    ], weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_FT, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    ft_ckpt = ART_DIR / "stage1_realscale_best.pt"
    t0 = time.time()

    print(f"\n=== FINETUNE FP32 ({EPOCHS_FT} epochs, Zoom-In + +-44deg Rotation + 38% Real EXT) ===", flush=True)
    for ep in range(EPOCHS_FT):
        ds_train.mild_aug = (ep >= EPOCHS_FT - 4)
        model.train()
        loss_acc, steps = 0.0, 0
        for imgs_u8, masks, boxes, clss, wts, _ in dl_train:
            imgs = gpu_aug(imgs_u8.to(device, non_blocking=True), augment=True, mild=ds_train.mild_aug)
            masks, boxes, clss, wts = masks.to(device, non_blocking=True), boxes.to(device, non_blocking=True), clss.to(device, non_blocking=True), wts.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(imgs)
            loss, _ = criterion(pred.float(), masks, boxes, clss, wts)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 6.0)
            scaler.step(optimizer)
            scaler.update()
            loss_acc += float(loss.detach())
            steps += 1
        scheduler.step()

        if (ep + 1) % 2 == 0 or ep >= EPOCHS_FT - 3:
            m_ov = eval_pytorch(model, dl_btc_ov, gpu_aug, device, conf_thresh=0.30)
            m_ext = eval_pytorch(model, dl_ext_val, gpu_aug, device, conf_thresh=0.30)
            score = 0.45 * m_ov["mAP50"] + 0.55 * m_ext["mAP50"]
            dt = time.time() - t0
            print(f"[FT Ep {ep+1:02d}/{EPOCHS_FT}] loss={loss_acc/steps:.3f} | "
                  f"BTC_OV mAP50={m_ov['mAP50']:.4f} P={m_ov['P']:.3f} R={m_ov['R']:.3f} | "
                  f"EXT_val mAP50={m_ext['mAP50']:.4f} P={m_ext['P']:.3f} R={m_ext['R']:.3f} FP_neg={m_ext['hard_neg_fp_rate']} [{dt:.0f}s]", flush=True)
            if score > best_score:
                best_score = score
                torch.save({"model": model.state_dict(), "ep": ep + 1, "m_ov": m_ov, "m_ext": m_ext}, ft_ckpt)
        else:
            print(f"[FT Ep {ep+1:02d}/{EPOCHS_FT}] loss={loss_acc/steps:.3f} [{time.time()-t0:.0f}s]", flush=True)

    ckpt_ft = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt_ft["model"])
    m_btc_clean_ft = eval_pytorch(model.to(device), dl_btc_clean, gpu_aug, device, conf_thresh=0.30)
    print(f"\n[FINETUNE BEST @ Ep {ckpt_ft['ep']}] BTC_Clean={m_btc_clean_ft['mAP50']:.4f} "
          f"| BTC_OV={ckpt_ft['m_ov']['mAP50']:.4f} | EXT_val={ckpt_ft['m_ext']['mAP50']:.4f}", flush=True)

    # ---------------- STAGE 2: QAT REFINEMENT (10 epochs) ---------------- #
    EPOCHS_QAT = 10
    print(f"\n=== STAGE 2: CONV+BN FUSION + FAKEQUANTIZE QAT ({EPOCHS_QAT} epochs) ===", flush=True)
    del optimizer, scheduler, scaler
    model_cpu = model.cpu()
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    fused_qat = FusedYOLOMicroQAT(model_cpu, enable_qat=True).to(device)
    del model_cpu
    ds_train.mild_aug = True
    fused_qat.train()
    with torch.no_grad():
        for i, (imgs_u8, *_rest) in enumerate(dl_train):
            fused_qat(gpu_aug(imgs_u8.to(device, non_blocking=True), augment=True, mild=True))
            if i >= 15:
                break

    opt_qat = torch.optim.AdamW(fused_qat.parameters(), lr=2.0e-4, weight_decay=1e-4)
    sch_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=EPOCHS_QAT, eta_min=1e-5)
    best_qat_score = -1.0
    qat_ckpt = ART_DIR / "qat_realscale_best.pt"
    from torch.ao.quantization import disable_observer, enable_observer

    for ep in range(EPOCHS_QAT):
        if ep == EPOCHS_QAT - 3:
            fused_qat.apply(disable_observer)
            print("[QAT] Froze FakeQuantize observers for final 3 settling epochs.", flush=True)
        fused_qat.train()
        loss_acc, steps = 0.0, 0
        for imgs_u8, masks, boxes, clss, wts, _ in dl_train:
            imgs = gpu_aug(imgs_u8.to(device, non_blocking=True), augment=True, mild=True)
            masks, boxes, clss, wts = masks.to(device, non_blocking=True), boxes.to(device, non_blocking=True), clss.to(device, non_blocking=True), wts.to(device, non_blocking=True)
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
        m_ov = eval_pytorch(fused_qat, dl_btc_ov, gpu_aug, device, conf_thresh=0.30)
        m_ext = eval_pytorch(fused_qat, dl_ext_val, gpu_aug, device, conf_thresh=0.30)
        if ep < EPOCHS_QAT - 3:
            fused_qat.apply(enable_observer)
        score = 0.45 * m_ov["mAP50"] + 0.55 * m_ext["mAP50"]
        print(f"[QAT Ep {ep+1:02d}/{EPOCHS_QAT}] loss={loss_acc/steps:.3f} | "
              f"BTC_OV mAP50={m_ov['mAP50']:.4f} P={m_ov['P']:.3f} R={m_ov['R']:.3f} | "
              f"EXT_val mAP50={m_ext['mAP50']:.4f} P={m_ext['P']:.3f} R={m_ext['R']:.3f} FP_neg={m_ext['hard_neg_fp_rate']} [{time.time()-t0:.0f}s]", flush=True)
        if score > best_qat_score or ep == EPOCHS_QAT - 1:
            if score > best_qat_score:
                best_qat_score = score
                torch.save({"model": fused_qat.state_dict(), "ep": ep + 1, "m_ov": m_ov, "m_ext": m_ext}, qat_ckpt)

    ckpt2 = torch.load(qat_ckpt, map_location="cpu", weights_only=False)
    fused_qat.load_state_dict(ckpt2["model"])
    fused_cpu = fused_qat.cpu().eval()
    del fused_qat, opt_qat, sch_qat, dl_train
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rep_pool = btc_tr[:140] + tta_tr[:90] + (ext_tr * 2)[:170]
    rng_rep = np.random.default_rng(79)
    rng_rep.shuffle(rep_pool)
    rep_imgs = []
    for p, *_ in rep_pool[:400]:
        im = read_bgr(p)
        if rng_rep.random() < 0.70:
            im = simulate_ov7670_bgr_cpu(im, rng_rep, mild=True)
        rep_imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)

    tflite_path = ART_DIR / "det_model_int8.tflite"
    tflite_bytes = export_fused_to_keras_and_tflite(fused_cpu, rep_imgs, tflite_path, verify_parity=True)
    export_to_c_arrays(tflite_bytes, ART_DIR, name="det_model")

    sweep_ov = eval_tflite_int8(tflite_bytes, dl_btc_ov)
    sweep_clean = eval_tflite_int8(tflite_bytes, dl_btc_clean)
    sweep_ext = eval_tflite_int8(tflite_bytes, dl_ext_val)

    print("BTC_OV7670_VAL INT8 Sweep:", json.dumps(sweep_ov, indent=2), flush=True)
    print("EXT_VAL        INT8 Sweep:", json.dumps(sweep_ext, indent=2), flush=True)

    best_th, best_th_score = 0.30, -1.0
    for th_s in ["0.25", "0.30", "0.35", "0.40", "0.45", "0.50"]:
        eo, ee = sweep_ov[th_s], sweep_ext[th_s]
        fp_neg = ee["hard_neg_fp_rate"] or 0.0
        comb = 0.40 * eo["P"] + 0.30 * eo["F1"] + 0.30 * ee["F1"] - 0.50 * fp_neg
        if comb > best_th_score:
            best_th_score = comb
            best_th = float(th_s)

    from esp32_simulator import simulate_tflite_esp32s3
    sim = simulate_tflite_esp32s3(tflite_bytes, include_intent_ms=2.0, verbose=True)
    real_cam = render_real_cam_vis(tflite_bytes, conf_thresh=best_th)
    real_cam_030 = render_real_cam_vis(tflite_bytes, conf_thresh=0.30) if best_th != 0.30 else real_cam
    print(f"\n[SELECTED CONF_THRESH = {best_th}] Real OV7670 assets:", json.dumps(real_cam, indent=2), flush=True)

    report = {
        "finetune_best": {"ep": ckpt_ft["ep"], "btc_clean": m_btc_clean_ft, "btc_ov": ckpt_ft["m_ov"], "ext_val": ckpt_ft["m_ext"]},
        "stage2_qat_best": {"ep": ckpt2["ep"], "btc_ov": ckpt2["m_ov"], "ext_val": ckpt2["m_ext"]},
        "int8_sweep_btc_clean": sweep_clean,
        "int8_sweep_btc_ov": sweep_ov,
        "int8_sweep_ext": sweep_ext,
        "recommended_conf_thresh": best_th,
        "esp32_sim": sim,
        "real_ov7670_assets_preds_030": real_cam_030,
        "real_ov7670_assets_preds_best": real_cam,
    }
    (ART_DIR / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Real-Scale + QAT report saved -> {ART_DIR / 'eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
