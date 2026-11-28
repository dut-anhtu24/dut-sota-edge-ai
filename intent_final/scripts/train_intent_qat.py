"""
2-Stage FP32 -> Conv+BN Fused FakeQuantize QAT Pipeline for Dual-Head TextCNNESP32
- Head 1 (intent): 5 classes (COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE)
- Head 2 (target_cls): 8 classes (bottle, cup, phone, book, mouse, box, toy_car, NONE)
- Total params: ~130K (< 200,000 limit), 100% TFLite Micro compatible.

Contract:
- Input    : int32 [1, 32] (0=PAD, 1=UNK, 2..=vocab[k])
- Output 0 : int8  [1, 5]  (intent logits)
- Output 1 : int8  [1, 8]  (target_cls logits)
- Ops      : ONLY GATHER, RESHAPE, CONV_2D, MAX_POOL_2D, CONCATENATION, FULLY_CONNECTED
"""
import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_DIR / "intent_final"
DATA_DIR = REPO_DIR / "datasets" / "intent_final"
ART_DIR = OUT_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

INTENTS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
INTENT_TO_ID = {k: i for i, k in enumerate(INTENTS)}
TARGET_CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car", "NONE"]
SEQ_LEN = 32

EMBED_DIM = 64
FILTERS = 80
SHARED_DIM = 96
HEAD_DIM = 48


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)


def tokenize_c_exact(norm_q: str, vocab_map: dict) -> np.ndarray:
    """Exact replica of main/logic.c tokenize()."""
    ids = np.zeros(SEQ_LEN, dtype=np.int32)
    toks = str(norm_q).split()
    for i, w in enumerate(toks[:SEQ_LEN]):
        ids[i] = vocab_map.get(w, 1)  # 1 = UNK
    return ids


def run_train():
    import torch
    import torch.nn as nn
    from torch.ao.quantization import (
        FakeQuantize,
        MovingAverageMinMaxObserver,
        MovingAveragePerChannelMinMaxObserver,
        disable_observer,
        enable_observer,
    )
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class IntentDualDataset(Dataset):
        def __init__(self, samples, vocab_map, augment=False):
            # samples: list of (norm_q, intent_id, cls_id, weight)
            self.samples = [
                (tokenize_c_exact(q, vocab_map), int(yi), int(yc), float(w))
                for q, yi, yc, w in samples
            ]
            self.augment = augment

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            ids, yi, yc, w = self.samples[idx]
            ids = ids.copy()
            if self.augment:
                rng = random
                nz = [i for i, v in enumerate(ids) if v != 0]
                n_tok = len(nz)
                if n_tok >= 4:
                    for i in range(n_tok):
                        if rng.random() < 0.06:
                            ids[i] = 1
                    if rng.random() < 0.10:
                        drop_i = rng.randrange(n_tok)
                        shifted = np.delete(ids, drop_i)
                        ids = np.append(shifted, 0).astype(np.int32)
                        n_tok -= 1
                if n_tok >= 4 and rng.random() < 0.10:
                    si = rng.randrange(n_tok - 1)
                    ids[si], ids[si + 1] = ids[si + 1], ids[si]
            return (
                torch.from_numpy(ids.astype(np.int64)),
                torch.tensor(yi, dtype=torch.long),
                torch.tensor(yc, dtype=torch.long),
                torch.tensor(w, dtype=torch.float32),
            )

    class Conv1dAs2dBNReLU6(nn.Module):
        def __init__(self, in_c, out_c, k):
            super().__init__()
            self.asym_k2 = (k == 2)
            pad_h = 0 if self.asym_k2 else (k - 1) // 2
            self.conv = nn.Conv2d(in_c, out_c, kernel_size=(k, 1), stride=1, padding=(pad_h, 0), bias=False)
            self.bn = nn.BatchNorm2d(out_c)
            self.act = nn.ReLU6(inplace=True)

        def forward(self, x):
            if self.asym_k2:
                # Match Keras Conv2D(padding="same") on kernel=(2, 1): pad 1 row at bottom
                x = nn.functional.pad(x, (0, 0, 0, 1))
            return self.act(self.bn(self.conv(x)))

    class TextCNNESP32Dual(nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.emb = nn.Embedding(vocab_size + 2, EMBED_DIM, padding_idx=0)
            self.b1 = Conv1dAs2dBNReLU6(EMBED_DIM, FILTERS, k=1)
            self.b2 = Conv1dAs2dBNReLU6(EMBED_DIM, FILTERS, k=2)
            self.b3 = Conv1dAs2dBNReLU6(EMBED_DIM, FILTERS, k=3)
            self.b5 = Conv1dAs2dBNReLU6(EMBED_DIM, FILTERS, k=5)
            self.pool = nn.MaxPool2d(kernel_size=(SEQ_LEN, 1), stride=1)
            self.drop = nn.Dropout(0.20)
            self.fc_shared = nn.Linear(FILTERS * 4, SHARED_DIM)
            self.act_shared = nn.ReLU6(inplace=True)

            self.fc_i1 = nn.Linear(SHARED_DIM, HEAD_DIM)
            self.act_i1 = nn.ReLU6(inplace=True)
            self.fc_i2 = nn.Linear(HEAD_DIM, len(INTENTS))

            self.fc_c1 = nn.Linear(SHARED_DIM, HEAD_DIM)
            self.act_c1 = nn.ReLU6(inplace=True)
            self.fc_c2 = nn.Linear(HEAD_DIM, len(TARGET_CLASSES))

        def forward(self, ids):
            x = self.emb(ids).permute(0, 2, 1).unsqueeze(-1)
            p1 = self.pool(self.b1(x)).flatten(1)
            p2 = self.pool(self.b2(x)).flatten(1)
            p3 = self.pool(self.b3(x)).flatten(1)
            p5 = self.pool(self.b5(x)).flatten(1)
            h = self.drop(torch.cat([p1, p2, p3, p5], dim=1))
            h = self.act_shared(self.fc_shared(h))
            out_i = self.fc_i2(self.act_i1(self.fc_i1(h)))
            out_c = self.fc_c2(self.act_c1(self.fc_c1(h)))
            return out_i, out_c

    def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
        fused = nn.Conv2d(
            conv.in_channels, conv.out_channels, conv.kernel_size,
            stride=conv.stride, padding=conv.padding, bias=True,
        )
        with torch.no_grad():
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            fused.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
            b = conv.bias if conv.bias is not None else torch.zeros_like(bn.bias)
            fused.bias.copy_((b - bn.running_mean) * scale + bn.bias)
        return fused

    class FusedTextCNNDualQAT(nn.Module):
        def __init__(self, src: TextCNNESP32Dual, enable_qat=True):
            super().__init__()

            def make_fq_w():
                return FakeQuantize(
                    observer=MovingAveragePerChannelMinMaxObserver,
                    quant_min=-127, quant_max=127, dtype=torch.qint8,
                    qscheme=torch.per_channel_symmetric, ch_axis=0,
                )

            def make_fq_a():
                return FakeQuantize(
                    observer=MovingAverageMinMaxObserver,
                    quant_min=-128, quant_max=127, dtype=torch.qint8,
                    qscheme=torch.per_tensor_affine,
                )

            self.qat = enable_qat
            self.emb = nn.Embedding(src.emb.num_embeddings, EMBED_DIM, padding_idx=0)
            self.emb.weight.data.copy_(src.emb.weight.data)

            self.c1 = fuse_conv_bn(src.b1.conv, src.b1.bn)
            self.c2 = fuse_conv_bn(src.b2.conv, src.b2.bn)
            self.c3 = fuse_conv_bn(src.b3.conv, src.b3.bn)
            self.c5 = fuse_conv_bn(src.b5.conv, src.b5.bn)
            self.pool = nn.MaxPool2d(kernel_size=(SEQ_LEN, 1), stride=1)

            def clone_lin(lin):
                out = nn.Linear(lin.in_features, lin.out_features)
                out.load_state_dict(lin.state_dict())
                return out

            self.fc_shared = clone_lin(src.fc_shared)
            self.fc_i1 = clone_lin(src.fc_i1)
            self.fc_i2 = clone_lin(src.fc_i2)
            self.fc_c1 = clone_lin(src.fc_c1)
            self.fc_c2 = clone_lin(src.fc_c2)
            self.relu6 = nn.ReLU6(inplace=True)

            self.fq_emb = make_fq_a()
            self.fq_w1, self.fq_a1 = make_fq_w(), make_fq_a()
            self.fq_w2, self.fq_a2 = make_fq_w(), make_fq_a()
            self.fq_w3, self.fq_a3 = make_fq_w(), make_fq_a()
            self.fq_w5, self.fq_a5 = make_fq_w(), make_fq_a()
            self.fq_wfs, self.fq_afs = make_fq_w(), make_fq_a()
            self.fq_wi1, self.fq_ai1 = make_fq_w(), make_fq_a()
            self.fq_wi2 = make_fq_w()
            self.fq_wc1, self.fq_ac1 = make_fq_w(), make_fq_a()
            self.fq_wc2 = make_fq_w()

        def set_qat(self, enabled: bool):
            self.qat = enabled

        def _conv_q(self, x, conv, fq_w, fq_a, asym_k2=False):
            if asym_k2:
                x = nn.functional.pad(x, (0, 0, 0, 1))
            w = fq_w(conv.weight) if self.qat else conv.weight
            y = self.relu6(nn.functional.conv2d(x, w, conv.bias, stride=1, padding=conv.padding))
            return fq_a(y) if self.qat else y

        def _lin_q(self, x, lin, fq_w, fq_a=None):
            w = fq_w(lin.weight) if self.qat else lin.weight
            y = nn.functional.linear(x, w, lin.bias)
            if fq_a is not None:
                y = self.relu6(y)
                y = fq_a(y) if self.qat else y
            return y

        def forward(self, ids):
            x = self.emb(ids).permute(0, 2, 1).unsqueeze(-1)
            if self.qat:
                x = self.fq_emb(x)
            p1 = self.pool(self._conv_q(x, self.c1, self.fq_w1, self.fq_a1, asym_k2=False)).flatten(1)
            p2 = self.pool(self._conv_q(x, self.c2, self.fq_w2, self.fq_a2, asym_k2=True)).flatten(1)
            p3 = self.pool(self._conv_q(x, self.c3, self.fq_w3, self.fq_a3, asym_k2=False)).flatten(1)
            p5 = self.pool(self._conv_q(x, self.c5, self.fq_w5, self.fq_a5, asym_k2=False)).flatten(1)
            h = self._lin_q(torch.cat([p1, p2, p3, p5], dim=1), self.fc_shared, self.fq_wfs, self.fq_afs)
            out_i = self._lin_q(self._lin_q(h, self.fc_i1, self.fq_wi1, self.fq_ai1), self.fc_i2, self.fq_wi2)
            out_c = self._lin_q(self._lin_q(h, self.fc_c1, self.fq_wc1, self.fq_ac1), self.fc_c2, self.fq_wc2)
            return out_i, out_c

    def eval_pytorch(model, loader):
        model.eval()
        ci, cc, tot = 0, 0, 0
        with torch.no_grad():
            for ids, yi, yc, _ in loader:
                oi, oc = model(ids.to(device))
                ci += int((oi.argmax(1).cpu() == yi).sum())
                cc += int((oc.argmax(1).cpu() == yc).sum())
                tot += len(yi)
        return ci / max(1, tot), cc / max(1, tot)

    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    vocab_map = {w: i + 2 for i, w in enumerate(vocab)}

    df_btc_tr = pd.read_csv(DATA_DIR / "train_btc.csv")
    df_aug_tr = pd.read_csv(DATA_DIR / "train_aug.csv")
    df_pseudo = pd.read_csv(DATA_DIR / "train_pseudo.csv")
    df_btc_va = pd.read_csv(DATA_DIR / "val_btc.csv")
    df_hard_va = pd.read_csv(DATA_DIR / "val_hard.csv")

    tr_samples = (
        [(q, INTENT_TO_ID[y], int(c), 1.0) for q, y, c in zip(df_btc_tr["question"], df_btc_tr["intent"], df_btc_tr["target_cls"])]
        + [(q, INTENT_TO_ID[y], int(c), 1.15) for q, y, c in zip(df_aug_tr["question"], df_aug_tr["intent"], df_aug_tr["target_cls"])] * 2
        + [(q, INTENT_TO_ID[y], int(c), 0.80) for q, y, c in zip(df_pseudo["question"], df_pseudo["intent"], df_pseudo["target_cls"])]
    )
    va_btc_samples = [(q, INTENT_TO_ID[y], int(c), 1.0) for q, y, c in zip(df_btc_va["question"], df_btc_va["intent"], df_btc_va["target_cls"])]
    va_hard_samples = [(q, INTENT_TO_ID[y], int(c), 1.0) for q, y, c in zip(df_hard_va["question"], df_hard_va["intent"], df_hard_va["target_cls"])]

    dl_tr = DataLoader(IntentDualDataset(tr_samples, vocab_map, augment=True), batch_size=64, shuffle=True)
    dl_va_btc = DataLoader(IntentDualDataset(va_btc_samples, vocab_map, augment=False), batch_size=128, shuffle=False)
    dl_va_hard = DataLoader(IntentDualDataset(va_hard_samples, vocab_map, augment=False), batch_size=128, shuffle=False)

    model = TextCNNESP32Dual(vocab_size=len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TextCNNESP32Dual params (with BN): {n_params:,} (< 200,000)", flush=True)

    ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.04)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=5e-5)

    best_s1, s1_path = -1.0, ART_DIR / "intent_s1_best.pt"
    for ep in range(28):
        model.train()
        for ids, yi, yc, w in dl_tr:
            ids, yi, yc, w = ids.to(device), yi.to(device), yc.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            oi, oc = model(ids)
            loss_i = (ce(oi, yi) * w).mean()
            loss_c = (ce(oc, yc) * w).mean()
            reg = 1e-4 * ((nn.functional.relu(oi.abs() - 8.0) ** 2).mean() + (nn.functional.relu(oc.abs() - 8.0) ** 2).mean())
            loss = loss_i + loss_c + reg
            loss.backward()
            opt.step()
        sch.step()
        bi, bc = eval_pytorch(model, dl_va_btc)
        hi, hc = eval_pytorch(model, dl_va_hard)
        sc = 0.25 * (bi + bc + hi + hc)
        if (ep + 1) % 7 == 0 or ep == 0:
            print(f"[S1 Ep {ep+1:02d}/28] btc=(int:{bi:.4f}, cls:{bc:.4f}) | hard=(int:{hi:.4f}, cls:{hc:.4f})", flush=True)
        if sc >= best_s1:
            best_s1 = sc
            torch.save(model.state_dict(), s1_path)

    model.load_state_dict(torch.load(s1_path, map_location="cpu", weights_only=False))
    fused = FusedTextCNNDualQAT(model.cpu(), enable_qat=True).to(device)
    fused.train()
    with torch.no_grad():
        for i, (ids, _, _, _) in enumerate(dl_tr):
            fused(ids.to(device))
            if i >= 12:
                break

    opt_q = torch.optim.AdamW(fused.parameters(), lr=3e-4, weight_decay=1e-4)
    sch_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=12, eta_min=1e-5)

    best_q, q_path = -1.0, ART_DIR / "intent_qat_best.pt"
    for ep in range(12):
        if ep == 8:
            fused.apply(disable_observer)
        fused.train()
        for ids, yi, yc, w in dl_tr:
            ids, yi, yc, w = ids.to(device), yi.to(device), yc.to(device), w.to(device)
            opt_q.zero_grad(set_to_none=True)
            oi, oc = fused(ids)
            loss_i = (ce(oi, yi) * w).mean()
            loss_c = (ce(oc, yc) * w).mean()
            reg = 1e-4 * ((nn.functional.relu(oi.abs() - 8.0) ** 2).mean() + (nn.functional.relu(oc.abs() - 8.0) ** 2).mean())
            loss = loss_i + loss_c + reg
            loss.backward()
            opt_q.step()
        sch_q.step()
        fused.apply(disable_observer)
        bi, bc = eval_pytorch(fused, dl_va_btc)
        hi, hc = eval_pytorch(fused, dl_va_hard)
        if ep < 8:
            fused.apply(enable_observer)
        sc = 0.25 * (bi + bc + hi + hc)
        if (ep + 1) % 3 == 0 or ep == 0:
            print(f"[QAT Ep {ep+1:02d}/12] btc=(int:{bi:.4f}, cls:{bc:.4f}) | hard=(int:{hi:.4f}, cls:{hc:.4f})", flush=True)
        if sc >= best_q:
            best_q = sc
            torch.save(fused.state_dict(), q_path)

    fused.load_state_dict(torch.load(q_path, map_location="cpu", weights_only=False))
    fused_cpu = fused.cpu().eval()
    fused_cpu.set_qat(False)

    # Save fused weights & parity test batch as pure numpy .npz for TF/Keras export
    test_ids = np.random.default_rng(42).integers(0, len(vocab) + 2, size=(1, SEQ_LEN), dtype=np.int32)
    with torch.no_grad():
        pt_i, pt_c = fused_cpu(torch.from_numpy(test_ids.astype(np.int64)))

    rng_r = random.Random(77)
    rep_pool = [tokenize_c_exact(q, vocab_map) for q, _, _, _ in tr_samples]
    rng_r.shuffle(rep_pool)
    rep_arr = np.stack(rep_pool[:500], axis=0).astype(np.int32)

    fused_params = (
        fused_cpu.emb.weight.numel()
        + sum(
            m.weight.numel() + m.bias.numel()
            for m in (
                fused_cpu.c1, fused_cpu.c2, fused_cpu.c3, fused_cpu.c5,
                fused_cpu.fc_shared, fused_cpu.fc_i1, fused_cpu.fc_i2, fused_cpu.fc_c1, fused_cpu.fc_c2,
            )
        )
    )
    print(f"[EXPORT-PREP] Fused TFLite params: {fused_params:,} (< 200,000)", flush=True)

    np.savez(
        ART_DIR / "fused_weights.npz",
        vocab_size=np.array([len(vocab)], dtype=np.int32),
        fused_params=np.array([fused_params], dtype=np.int32),
        emb_w=fused_cpu.emb.weight.detach().numpy(),
        c1_w=fused_cpu.c1.weight.detach().numpy().transpose(2, 3, 1, 0),
        c1_b=fused_cpu.c1.bias.detach().numpy(),
        c2_w=fused_cpu.c2.weight.detach().numpy().transpose(2, 3, 1, 0),
        c2_b=fused_cpu.c2.bias.detach().numpy(),
        c3_w=fused_cpu.c3.weight.detach().numpy().transpose(2, 3, 1, 0),
        c3_b=fused_cpu.c3.bias.detach().numpy(),
        c5_w=fused_cpu.c5.weight.detach().numpy().transpose(2, 3, 1, 0),
        c5_b=fused_cpu.c5.bias.detach().numpy(),
        fcs_w=fused_cpu.fc_shared.weight.detach().numpy().T,
        fcs_b=fused_cpu.fc_shared.bias.detach().numpy(),
        fci1_w=fused_cpu.fc_i1.weight.detach().numpy().T,
        fci1_b=fused_cpu.fc_i1.bias.detach().numpy(),
        fci2_w=fused_cpu.fc_i2.weight.detach().numpy().T,
        fci2_b=fused_cpu.fc_i2.bias.detach().numpy(),
        fcc1_w=fused_cpu.fc_c1.weight.detach().numpy().T,
        fcc1_b=fused_cpu.fc_c1.bias.detach().numpy(),
        fcc2_w=fused_cpu.fc_c2.weight.detach().numpy().T,
        fcc2_b=fused_cpu.fc_c2.bias.detach().numpy(),
        test_ids=test_ids,
        pt_i=pt_i.numpy(),
        pt_c=pt_c.numpy(),
        rep_arr=rep_arr,
    )


def write_c_array(tflite_bytes: bytes, out_dir: Path, name="textcnn_model"):
    rows = ",\n".join(
        "  " + ", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 16])
        for i in range(0, len(tflite_bytes), 16)
    )
    (out_dir / f"{name}.h").write_text(
        f"#pragma once\nextern const unsigned char {name}[];\nextern const unsigned int {name}_len;\n",
        encoding="utf-8",
    )
    (out_dir / f"{name}.cc").write_text(
        f'#include "{name}.h"\nalignas(16) const unsigned char {name}[] = {{\n{rows}\n}};\nconst unsigned int {name}_len = {len(tflite_bytes)};\n',
        encoding="utf-8",
    )
    print(f"[C-EXPORT] Wrote {out_dir / (name + '.cc')} & .h ({len(tflite_bytes):,} bytes)")


def run_export():
    import tensorflow as tf

    npz = np.load(ART_DIR / "fused_weights.npz")
    fused_params = int(npz["fused_params"][0])

    class GatherEmbedding(tf.keras.layers.Layer):
        def __init__(self, w_np, **kwargs):
            super().__init__(**kwargs)
            self.w = tf.constant(w_np, dtype=tf.float32)

        def call(self, x_ids):
            return tf.gather(self.w, x_ids)

    inp = tf.keras.Input(shape=(SEQ_LEN,), batch_size=1, dtype="int32", name="ids")
    x = GatherEmbedding(npz["emb_w"], name="emb")(inp)
    x = tf.keras.layers.Reshape((SEQ_LEN, 1, EMBED_DIM), name="reshape_4d")(x)

    branches = []
    for k, w_key, b_key, name in [
        (1, "c1_w", "c1_b", "b1"),
        (2, "c2_w", "c2_b", "b2"),
        (3, "c3_w", "c3_b", "b3"),
        (5, "c5_w", "c5_b", "b5"),
    ]:
        conv_l = tf.keras.layers.Conv2D(FILTERS, (k, 1), strides=1, padding="same", use_bias=True, name=f"{name}_conv")
        y = conv_l(x)
        conv_l.set_weights([npz[w_key], npz[b_key]])
        y = tf.keras.layers.ReLU(max_value=6.0, name=f"{name}_relu6")(y)
        y = tf.keras.layers.MaxPool2D(pool_size=(SEQ_LEN, 1), strides=1, name=f"{name}_pool")(y)
        branches.append(y)

    cat = tf.keras.layers.Concatenate(axis=-1, name="concat")(branches)
    flat = tf.keras.layers.Reshape((FILTERS * 4,), name="flatten")(cat)

    ds = tf.keras.layers.Dense(SHARED_DIM, use_bias=True, name="fc_shared")
    h = ds(flat)
    ds.set_weights([npz["fcs_w"], npz["fcs_b"]])
    h = tf.keras.layers.ReLU(max_value=6.0, name="fc_shared_relu6")(h)

    di1 = tf.keras.layers.Dense(HEAD_DIM, use_bias=True, name="fc_i1")
    hi = di1(h)
    di1.set_weights([npz["fci1_w"], npz["fci1_b"]])
    hi = tf.keras.layers.ReLU(max_value=6.0, name="fc_i1_relu6")(hi)
    di2 = tf.keras.layers.Dense(len(INTENTS), use_bias=True, name="fc_i2")
    out_i = di2(hi)
    di2.set_weights([npz["fci2_w"], npz["fci2_b"]])

    dc1 = tf.keras.layers.Dense(HEAD_DIM, use_bias=True, name="fc_c1")
    hc = dc1(h)
    dc1.set_weights([npz["fcc1_w"], npz["fcc1_b"]])
    hc = tf.keras.layers.ReLU(max_value=6.0, name="fc_c1_relu6")(hc)
    dc2 = tf.keras.layers.Dense(len(TARGET_CLASSES), use_bias=True, name="fc_c2")
    out_c = dc2(hc)
    dc2.set_weights([npz["fcc2_w"], npz["fcc2_b"]])

    km = tf.keras.Model(inp, [out_i, out_c])

    kr_i, kr_c = km(npz["test_ids"], training=False)
    diff_i = float(np.abs(npz["pt_i"] - kr_i.numpy()).max())
    diff_c = float(np.abs(npz["pt_c"] - kr_c.numpy()).max())
    print(f"[PARITY CHECK] max_diff intent={diff_i:.2e} | cls={diff_c:.2e}")
    assert diff_i < 1e-4 and diff_c < 1e-4, f"Keras mismatch! {diff_i}, {diff_c}"

    rep_arr = npz["rep_arr"]

    def rep_gen():
        for i in range(len(rep_arr)):
            yield [rep_arr[i:i + 1]]

    converter = tf.lite.TFLiteConverter.from_keras_model(km)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()

    tflite_path = ART_DIR / "textcnn_model_int8.tflite"
    tflite_path.write_bytes(tflite_bytes)
    print(f"[EXPORT] Saved INT8 TFLite -> {tflite_path} ({len(tflite_bytes):,} bytes)")

    write_c_array(tflite_bytes, ART_DIR, name="textcnn_model")
    write_c_array(tflite_bytes, REPO_DIR / "main" / "models", name="textcnn_model")
    for vf in ("vocab.cc", "vocab.h"):
        (REPO_DIR / "main" / "models" / vf).write_text((ART_DIR / vf).read_text(encoding="utf-8"), encoding="utf-8")

    # Evaluate pure INT8 TFLite
    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    vocab_map = {w: i + 2 for i, w in enumerate(vocab)}
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_dets = interp.get_output_details()
    ops = sorted({d["op_name"] for d in interp._get_ops_details()})

    # Identify which output tensor is 5-dim (intent) vs 8-dim (cls)
    det_i = next(d for d in out_dets if d["shape"][-1] == len(INTENTS))
    det_c = next(d for d in out_dets if d["shape"][-1] == len(TARGET_CLASSES))

    def eval_df(df_path):
        df = pd.read_csv(df_path)
        ci, cc, tot = 0, 0, len(df)
        for q, yi_s, yc in zip(df["question"], df["intent"], df["target_cls"]):
            ids = tokenize_c_exact(q, vocab_map).astype(np.int32)[None, :]
            interp.set_tensor(in_det["index"], ids)
            interp.invoke()
            qi = interp.get_tensor(det_i["index"])[0]
            qc = interp.get_tensor(det_c["index"])[0]
            # Argmax on int8 logits preserves exact order as dequantized float
            if int(np.argmax(qi)) == INTENT_TO_ID[yi_s]:
                ci += 1
            if int(np.argmax(qc)) == int(yc):
                cc += 1
        return ci / tot, cc / tot

    btc_i, btc_c = eval_df(DATA_DIR / "val_btc.csv")
    hard_i, hard_c = eval_df(DATA_DIR / "val_hard.csv")
    print(f"[PURE INT8] val_btc : intent={btc_i:.4f}, target_cls={btc_c:.4f}")
    print(f"[PURE INT8] val_hard: intent={hard_i:.4f}, target_cls={hard_c:.4f}")
    print(f"[PURE INT8] Ops={ops} | Outputs={[d['shape'].tolist() for d in out_dets]}")

    report = {
        "fused_params": fused_params,
        "vocab_len": len(vocab),
        "tflite_bytes": len(tflite_bytes),
        "ops": ops,
        "int8_val_btc_intent_acc": round(btc_i, 4),
        "int8_val_btc_cls_acc": round(btc_c, 4),
        "int8_val_hard_intent_acc": round(hard_i, 4),
        "int8_val_hard_cls_acc": round(hard_c, 4),
    }
    (ART_DIR / "intent_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "train", "export"], default="all")
    args = ap.parse_args()
    set_seed(2026)
    if args.mode in ("all", "train"):
        run_train()
    if args.mode in ("all", "export"):
        run_export()
