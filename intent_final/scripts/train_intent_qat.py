"""
2-Stage FP32 -> Conv+BN Fused FakeQuantize QAT Pipeline for TextCNNESP32 Intent Classifier
(5 classes: COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE; ~43K params; 100% TFLite Micro compatible).

Matches main/infer.cc & main/logic.c contract:
- Input : int32 [1, 32] (token IDs from learned vocab: 0=PAD, 1=UNK, 2..=vocab[k])
- Output: int8  [1, 5]
- Ops   : ONLY GATHER, RESHAPE, CONV_2D, MAX_POOL_2D, CONCATENATION, FULLY_CONNECTED
  (zero SELECT_V2 / EXPAND_DIMS / LESS ops; 100% covered by main/model_config.h!)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import copy
import json
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
OUT_DIR = REPO_DIR / "intent_final"
DATA_DIR = REPO_DIR / "datasets" / "intent_final"
ART_DIR = OUT_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

INTENTS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
INTENT_TO_ID = {k: i for i, k in enumerate(INTENTS)}
SEQ_LEN = 32


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize_c_exact(norm_q: str, vocab_map: dict) -> np.ndarray:
    """Exact replica of main/logic.c tokenize()."""
    ids = np.zeros(SEQ_LEN, dtype=np.int32)
    toks = norm_q.split()
    for i, w in enumerate(toks[:SEQ_LEN]):
        ids[i] = vocab_map.get(w, 1)  # 1 = UNK
    return ids


class IntentDataset(Dataset):
    def __init__(self, samples, vocab_map, augment=False):
        """samples: list of (norm_q, label_id, weight)."""
        self.samples = [(tokenize_c_exact(q, vocab_map), int(y), float(w)) for q, y, w in samples]
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids, y, w = self.samples[idx]
        ids = ids.copy()
        if self.augment:
            rng = random
            nz = [i for i, v in enumerate(ids) if v != 0]
            n_tok = len(nz)
            # Token dropout to UNK(1) or drop+shift
            if n_tok >= 4:
                for i in range(n_tok):
                    if rng.random() < 0.08:
                        ids[i] = 1
                if rng.random() < 0.12:
                    drop_i = rng.randrange(n_tok)
                    shifted = np.delete(ids, drop_i)
                    ids = np.append(shifted, 0).astype(np.int32)
                    n_tok -= 1
            # Mild adjacent word swap
            if n_tok >= 4 and rng.random() < 0.12:
                si = rng.randrange(n_tok - 1)
                ids[si], ids[si + 1] = ids[si + 1], ids[si]
        return torch.from_numpy(ids.astype(np.int64)), torch.tensor(y, dtype=torch.long), torch.tensor(w, dtype=torch.float32)


class Conv1dAs2dBNReLU6(nn.Module):
    """Symmetric 1D Conv over [B, C, L, 1] using Conv2d(k, 1) + BN + ReLU6."""
    def __init__(self, in_c, out_c, k):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=(k, 1), stride=1, padding=((k - 1) // 2, 0), bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class TextCNNESP32(nn.Module):
    def __init__(self, vocab_size, embed_dim=48, filters=48, num_classes=5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 2, embed_dim, padding_idx=0)
        self.b1 = Conv1dAs2dBNReLU6(embed_dim, filters, k=1)
        self.b3 = Conv1dAs2dBNReLU6(embed_dim, filters, k=3)
        self.b5 = Conv1dAs2dBNReLU6(embed_dim, filters, k=5)
        self.pool = nn.MaxPool2d(kernel_size=(SEQ_LEN, 1), stride=1)
        self.drop = nn.Dropout(0.20)
        self.fc1 = nn.Linear(filters * 3, 48)
        self.act1 = nn.ReLU6(inplace=True)
        self.fc2 = nn.Linear(48, num_classes)

    def forward(self, ids):
        # ids: [B, 32] -> emb [B, 32, 48] -> [B, 48, 32, 1]
        x = self.emb(ids).permute(0, 2, 1).unsqueeze(-1)
        p1 = self.pool(self.b1(x)).flatten(1)
        p3 = self.pool(self.b3(x)).flatten(1)
        p5 = self.pool(self.b5(x)).flatten(1)
        h = self.drop(torch.cat([p1, p3, p5], dim=1))
        h = self.act1(self.fc1(h))
        return self.fc2(h)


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


class FusedTextCNNQAT(nn.Module):
    def __init__(self, src: TextCNNESP32, enable_qat=True):
        super().__init__()
        from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver, MovingAveragePerChannelMinMaxObserver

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
        self.emb = copy.deepcopy(src.emb)
        self.fq_emb_w = make_fq_w()
        self.fq_emb_a = make_fq_a()

        self.c1 = fuse_conv_bn(src.b1.conv, src.b1.bn)
        self.c3 = fuse_conv_bn(src.b3.conv, src.b3.bn)
        self.c5 = fuse_conv_bn(src.b5.conv, src.b5.bn)
        self.fq_c1_w, self.fq_c1_a = make_fq_w(), make_fq_a()
        self.fq_c3_w, self.fq_c3_a = make_fq_w(), make_fq_a()
        self.fq_c5_w, self.fq_c5_a = make_fq_w(), make_fq_a()

        self.pool = nn.MaxPool2d(kernel_size=(SEQ_LEN, 1), stride=1)
        self.relu6 = nn.ReLU6(inplace=True)
        self.fc1 = copy.deepcopy(src.fc1)
        self.fq_fc1_w, self.fq_fc1_a = make_fq_w(), make_fq_a()
        self.fc2 = copy.deepcopy(src.fc2)
        self.fq_fc2_w, self.fq_fc2_a = make_fq_w(), make_fq_a()

    def set_qat(self, enabled: bool):
        self.qat = enabled

    def forward(self, ids):
        ew = self.fq_emb_w(self.emb.weight) if self.qat else self.emb.weight
        x = nn.functional.embedding(ids, ew, padding_idx=0)
        if self.qat:
            x = self.fq_emb_a(x)
        x = x.permute(0, 2, 1).unsqueeze(-1)

        def run_branch(conv, fqw, fqa):
            w = fqw(conv.weight) if self.qat else conv.weight
            y = self.relu6(nn.functional.conv2d(x, w, conv.bias, stride=conv.stride, padding=conv.padding))
            if self.qat:
                y = fqa(y)
            return self.pool(y).flatten(1)

        cat = torch.cat([
            run_branch(self.c1, self.fq_c1_w, self.fq_c1_a),
            run_branch(self.c3, self.fq_c3_w, self.fq_c3_a),
            run_branch(self.c5, self.fq_c5_w, self.fq_c5_a),
        ], dim=1)

        w1 = self.fq_fc1_w(self.fc1.weight) if self.qat else self.fc1.weight
        h = self.relu6(nn.functional.linear(cat, w1, self.fc1.bias))
        if self.qat:
            h = self.fq_fc1_a(h)
        w2 = self.fq_fc2_w(self.fc2.weight) if self.qat else self.fc2.weight
        out = nn.functional.linear(h, w2, self.fc2.bias)
        if self.qat:
            out = self.fq_fc2_a(out)
        return out


@torch.no_grad()
def eval_pytorch(model, loader, device):
    was_train = model.training
    model.eval()
    correct, total = 0, 0
    for ids, y, _ in loader:
        pred = model(ids.to(device)).argmax(dim=1).cpu()
        correct += int((pred == y).sum())
        total += len(y)
    if was_train:
        model.train()
    return correct / max(1, total)


def export_to_keras_and_tflite(fused_cpu: FusedTextCNNQAT, vocab_size: int, rep_ids: list, out_tflite: Path):
    import tensorflow as tf
    fused_cpu.eval()
    prev_qat = fused_cpu.qat
    fused_cpu.set_qat(False)

    class GatherEmbedding(tf.keras.layers.Layer):
        def __init__(self, w_np, **kwargs):
            super().__init__(**kwargs)
            self.w = tf.constant(w_np, dtype=tf.float32)
        def call(self, x_ids):
            return tf.gather(self.w, x_ids)

    inp = tf.keras.Input(shape=(SEQ_LEN,), batch_size=1, dtype="int32", name="ids")
    x = GatherEmbedding(fused_cpu.emb.weight.detach().numpy(), name="emb")(inp)

    x = tf.keras.layers.Reshape((SEQ_LEN, 1, 48), name="reshape_4d")(x)

    branches = []
    for k, pt_c, name in [(1, fused_cpu.c1, "b1"), (3, fused_cpu.c3, "b3"), (5, fused_cpu.c5, "b5")]:
        conv_l = tf.keras.layers.Conv2D(48, (k, 1), strides=1, padding="same", use_bias=True, name=f"{name}_conv")
        y = conv_l(x)
        # PyTorch Conv2d [out_c, in_c, kh, kw] -> Keras [kh, kw, in_c, out_c]
        conv_l.set_weights([pt_c.weight.detach().numpy().transpose(2, 3, 1, 0), pt_c.bias.detach().numpy()])
        y = tf.keras.layers.ReLU(max_value=6.0, name=f"{name}_relu6")(y)
        y = tf.keras.layers.MaxPool2D(pool_size=(SEQ_LEN, 1), strides=1, name=f"{name}_pool")(y)
        branches.append(y)

    cat = tf.keras.layers.Concatenate(axis=-1, name="concat")(branches)
    flat = tf.keras.layers.Reshape((144,), name="flatten")(cat)

    d1 = tf.keras.layers.Dense(48, use_bias=True, name="fc1")
    h = d1(flat)
    d1.set_weights([fused_cpu.fc1.weight.detach().numpy().T, fused_cpu.fc1.bias.detach().numpy()])
    h = tf.keras.layers.ReLU(max_value=6.0, name="fc1_relu6")(h)

    d2 = tf.keras.layers.Dense(5, use_bias=True, name="fc2")
    out = d2(h)
    d2.set_weights([fused_cpu.fc2.weight.detach().numpy().T, fused_cpu.fc2.bias.detach().numpy()])

    km = tf.keras.Model(inp, out)

    # Parity check
    test_ids = np.random.default_rng(42).integers(0, vocab_size + 2, size=(1, SEQ_LEN), dtype=np.int32)
    with torch.no_grad():
        pt_out = fused_cpu(torch.from_numpy(test_ids.astype(np.int64))).numpy()
    kr_out = km(test_ids, training=False).numpy()
    max_diff = float(np.abs(pt_out - kr_out).max())
    print(f"[PARITY CHECK] Max |PyTorch_Fused - Keras_FP32| = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Keras mismatch! {max_diff}"

    def rep_gen():
        for arr in rep_ids:
            yield [arr[None].astype(np.int32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(km)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()
    out_tflite.write_bytes(tflite_bytes)
    print(f"[EXPORT] Saved INT8 TFLite -> {out_tflite} ({len(tflite_bytes):,} bytes)")
    fused_cpu.set_qat(prev_qat)
    return tflite_bytes


def eval_tflite_int8(tflite_bytes: bytes, loader):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    ops = sorted({d["op_name"] for d in interp._get_ops_details()})
    correct, total = 0, 0
    per_cls = {i: [0, 0] for i in range(5)}
    for ids, y, _ in loader:
        arr = ids.numpy().astype(np.int32)
        for b in range(arr.shape[0]):
            interp.set_tensor(in_det["index"], arr[b:b + 1])
            interp.invoke()
            q_out = interp.get_tensor(out_det["index"])[0]
            pred = int(np.argmax(q_out))
            gt = int(y[b])
            per_cls[gt][1] += 1
            if pred == gt:
                correct += 1
                per_cls[gt][0] += 1
            total += 1
    return correct / max(1, total), {INTENTS[k]: round(v[0] / max(1, v[1]), 4) for k, v in per_cls.items()}, ops, (in_det["shape"].tolist(), in_det["dtype"].__name__), (out_det["shape"].tolist(), out_det["dtype"].__name__)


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


def main():
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    vocab_map = {w: i + 2 for i, w in enumerate(vocab)}

    df_btc_tr = pd.read_csv(DATA_DIR / "train_btc.csv")
    df_aug_tr = pd.read_csv(DATA_DIR / "train_aug.csv")
    df_pseudo = pd.read_csv(DATA_DIR / "train_pseudo.csv")
    df_btc_va = pd.read_csv(DATA_DIR / "val_btc.csv")
    df_hard_va = pd.read_csv(DATA_DIR / "val_hard.csv")

    tr_samples = (
        [(q, INTENT_TO_ID[y], 1.0) for q, y in zip(df_btc_tr["question"], df_btc_tr["intent"])]
        + [(q, INTENT_TO_ID[y], 1.15) for q, y in zip(df_aug_tr["question"], df_aug_tr["intent"])] * 2
        + [(q, INTENT_TO_ID[y], 0.80) for q, y in zip(df_pseudo["question"], df_pseudo["intent"])]
    )
    va_btc_samples = [(q, INTENT_TO_ID[y], 1.0) for q, y in zip(df_btc_va["question"], df_btc_va["intent"])]
    va_hard_samples = [(q, INTENT_TO_ID[y], 1.0) for q, y in zip(df_hard_va["question"], df_hard_va["intent"])]

    dl_tr = DataLoader(IntentDataset(tr_samples, vocab_map, augment=True), batch_size=64, shuffle=True)
    dl_va_btc = DataLoader(IntentDataset(va_btc_samples, vocab_map, augment=False), batch_size=128, shuffle=False)
    dl_va_hard = DataLoader(IntentDataset(va_hard_samples, vocab_map, augment=False), batch_size=128, shuffle=False)

    model = TextCNNESP32(vocab_size=len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TextCNNESP32 params: {n_params:,} (Total Detect+Intent = {112972 + n_params:,} / 400,000)", flush=True)

    ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.04)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=5e-5)

    best_s1, s1_path = -1.0, ART_DIR / "intent_s1_best.pt"
    for ep in range(28):
        model.train()
        for ids, y, w in dl_tr:
            ids, y, w = ids.to(device), y.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(ids)
            loss = (ce(out, y) * w).mean() + 1e-4 * (nn.functional.relu(out.abs() - 8.0) ** 2).mean()
            loss.backward()
            opt.step()
        sch.step()
        a_btc = eval_pytorch(model, dl_va_btc, device)
        a_hard = eval_pytorch(model, dl_va_hard, device)
        sc = 0.5 * a_btc + 0.5 * a_hard
        if (ep + 1) % 7 == 0 or ep == 0:
            print(f"[S1 Ep {ep+1:02d}/28] val_btc={a_btc:.4f} | val_hard={a_hard:.4f}", flush=True)
        if sc >= best_s1:
            best_s1 = sc
            torch.save(model.state_dict(), s1_path)

    model.load_state_dict(torch.load(s1_path, map_location="cpu", weights_only=False))
    fused = FusedTextCNNQAT(model.cpu(), enable_qat=True).to(device)
    fused.train()
    with torch.no_grad():
        for i, (ids, _, _) in enumerate(dl_tr):
            fused(ids.to(device))
            if i >= 12:
                break

    opt_q = torch.optim.AdamW(fused.parameters(), lr=3e-4, weight_decay=1e-4)
    sch_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=12, eta_min=1e-5)
    from torch.ao.quantization import disable_observer, enable_observer

    best_q, q_path = -1.0, ART_DIR / "intent_qat_best.pt"
    for ep in range(12):
        if ep == 8:
            fused.apply(disable_observer)
        fused.train()
        for ids, y, w in dl_tr:
            ids, y, w = ids.to(device), y.to(device), w.to(device)
            opt_q.zero_grad(set_to_none=True)
            out = fused(ids)
            loss = (ce(out, y) * w).mean() + 1e-4 * (nn.functional.relu(out.abs() - 8.0) ** 2).mean()
            loss.backward()
            opt_q.step()
        sch_q.step()
        fused.apply(disable_observer)
        a_btc = eval_pytorch(fused, dl_va_btc, device)
        a_hard = eval_pytorch(fused, dl_va_hard, device)
        if ep < 8:
            fused.apply(enable_observer)
        sc = 0.5 * a_btc + 0.5 * a_hard
        if (ep + 1) % 3 == 0 or ep == 0:
            print(f"[QAT Ep {ep+1:02d}/12] val_btc={a_btc:.4f} | val_hard={a_hard:.4f}", flush=True)
        if sc >= best_q:
            best_q = sc
            torch.save(fused.state_dict(), q_path)

    fused.load_state_dict(torch.load(q_path, map_location="cpu", weights_only=False))
    fused_cpu = fused.cpu().eval()

    rng_r = random.Random(77)
    rep_pool = [tokenize_c_exact(q, vocab_map) for q, _, _ in tr_samples]
    rng_r.shuffle(rep_pool)
    tflite_path = ART_DIR / "textcnn_model_int8.tflite"
    tflite_bytes = export_to_keras_and_tflite(fused_cpu, len(vocab), rep_pool[:400], tflite_path)
    write_c_array(tflite_bytes, ART_DIR, name="textcnn_model")
    write_c_array(tflite_bytes, REPO_DIR / "main" / "models", name="textcnn_model")
    for vf in ("vocab.cc", "vocab.h"):
        (REPO_DIR / "main" / "models" / vf).write_text((ART_DIR / vf).read_text(encoding="utf-8"), encoding="utf-8")

    acc_btc_i8, cls_btc_i8, ops, in_spec, out_spec = eval_tflite_int8(tflite_bytes, dl_va_btc)
    acc_hard_i8, cls_hard_i8, _, _, _ = eval_tflite_int8(tflite_bytes, dl_va_hard)
    print(f"\n[PURE INT8] val_btc={acc_btc_i8:.4f} {cls_btc_i8}")
    print(f"[PURE INT8] val_hard={acc_hard_i8:.4f} {cls_hard_i8}")
    print(f"[PURE INT8] Input={in_spec}, Output={out_spec}, Ops={ops}")

    report = {
        "params": n_params,
        "total_detect_plus_intent_params": 112972 + n_params,
        "vocab_len": len(vocab),
        "tflite_bytes": len(tflite_bytes),
        "input_spec": in_spec,
        "output_spec": out_spec,
        "ops": ops,
        "int8_val_btc_acc": round(acc_btc_i8, 4),
        "int8_val_btc_per_cls": cls_btc_i8,
        "int8_val_hard_acc": round(acc_hard_i8, 4),
        "int8_val_hard_per_cls": cls_hard_i8,
    }
    (ART_DIR / "intent_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
