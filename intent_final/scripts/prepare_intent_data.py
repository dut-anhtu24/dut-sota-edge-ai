"""
Prepare Final-Round Intent Dataset (5 classes: COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE):
1. Stratified 80/20 split of BTC `intent_train.csv` -> `train_btc.csv` (4,800) & `val_btc.csv` (1,200).
2. Generate diverse Vietnamese (unaccented ASCII matching logic.c normalize_text) + English
   paraphrase augmentations & hard-negative OUT_OF_SCOPE attribute/OOC-object traps (`train_aug.csv` & `val_hard.csv`).
3. 5-fold TF-IDF + Logistic/MLP + TextCNN teacher ensemble with 3-view text TTA on `intent_test.csv` (4,000)
   to harvest high-confidence (`>= 0.90`) pseudo-labels (`train_pseudo.csv`).
4. Build data-driven learned vocabulary (`vocab.json`, `vocab.cc`, `vocab.h`) synced to SEQ_LEN=32.
"""
import os
import re
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
BTC_DATA = REPO_DIR / "datasets" / "btc"
OUT_DIR = REPO_DIR / "intent_final"
DATA_DIR = REPO_DIR / "datasets" / "intent_final"
ART_DIR = OUT_DIR / "artifacts"
for d in (DATA_DIR, ART_DIR):
    d.mkdir(parents=True, exist_ok=True)

INTENTS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
INTENT_TO_ID = {k: i for i, k in enumerate(INTENTS)}
SEQ_LEN = 32

TARGET_OBJS_VN = [
    "chai", "chai nuoc", "chai nhua",
    "coc", "cai coc", "ly", "cai ly", "tach",
    "dien thoai", "smartphone", "dien thoai di dong",
    "sach", "quyen sach", "cuon sach", "vo",
    "chuot", "con chuot", "chuot may tinh",
    "hop", "cai hop", "thung", "thung giay", "hop giay",
    "xe do choi", "o to do choi", "xe hoi do choi", "mo hinh xe",
]
OOC_OBJS_VN = [
    "remote", "dieu khien", "chia khoa", "laptop", "may tinh xach tay",
    "ban phim", "tai nghe", "kinh mat", "cay but", "but bi", "cai bat",
    "cai dia", "cai thia", "dong ho", "tui xach", "ba lo", "binh hoa",
    "quat", "den ban", "goi", "cai ghe", "cai ban", "qua tao", "banh mi",
]


def normalize_text_c_style(s: str) -> str:
    """Exact replica of main/logic.c normalize_text()."""
    out = []
    for ch in s:
        if "A" <= ch <= "Z":
            out.append(ch.lower())
        elif ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "_":
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def build_synthetic_samples(seed=2026):
    rng = random.Random(seed)
    rows = []

    prefixes = ["", "cho hoi ", "xin hoi ", "cho minh hoi ", "cho toi hoi ", "ban oi ", "ad oi ", "giup minh ", "hay cho biet "]
    suffixes = ["", " vay", " nhi", " a", " trong anh", " trong khung hinh", " trong hinh nay", " tren ban", " giup minh"]

    def add(q, intent):
        nq = normalize_text_c_style(q)
        if nq:
            rows.append((nq, intent))

    # 1. COUNT
    count_tmpls = [
        "co bao nhieu {obj}", "co may {obj}", "dem so luong {obj}", "dem giup {obj}",
        "tong cong co may {obj}", "trong anh co may {obj}", "co tat ca bao nhieu {obj}",
        "so luong {obj} la bao nhieu", "dem xem co may cai {obj}", "bao nhieu {obj}",
        "how many {en} are there", "count {en}",
    ]
    en_objs = ["bottles", "cups", "phones", "books", "mice", "boxes", "toy cars"]
    for _ in range(420):
        obj = rng.choice(TARGET_OBJS_VN)
        en = rng.choice(en_objs)
        t = rng.choice(count_tmpls)
        q = rng.choice(prefixes) + t.format(obj=obj, en=en) + rng.choice(suffixes)
        add(q, "COUNT")

    # 2. EXIST
    exist_tmpls = [
        "co {obj} khong", "co {obj} nao khong", "trong hinh co {obj} khong",
        "co thay {obj} nao o day khong", "co xuat hien {obj} khong",
        "co {obj} khong vay", "co {obj} ko", "trong anh co {obj} ko",
        "is there any {en}", "does the image have {en}",
    ]
    for _ in range(420):
        obj = rng.choice(TARGET_OBJS_VN)
        en = rng.choice(en_objs)
        t = rng.choice(exist_tmpls)
        q = rng.choice(prefixes) + t.format(obj=obj, en=en) + ("" if "khong" in t or "ko" in t or "?" in t else rng.choice(suffixes))
        add(q, "EXIST")

    # 3. LIST
    list_tmpls = [
        "liet ke cac vat the", "liet ke nhung mon do co trong anh",
        "co nhung vat gi trong hinh", "co nhung do vat nao",
        "trong anh co gi", "co nhung gi tren ban", "ke ten cac do vat",
        "co bao nhieu loai vat the khac nhau", "co nhung nhom do vat nao",
        "nhan dien tat ca vat the", "list all objects", "what objects are in the image",
        "what is on the table", "co may loai do vat",
    ]
    for _ in range(420):
        t = rng.choice(list_tmpls)
        q = rng.choice(prefixes) + t + rng.choice(suffixes)
        add(q, "LIST")

    # 4. LOCATION
    loc_tmpls = [
        "{obj} nam o dau", "{obj} o vi tri nao", "{obj} o ben trai giua hay phai",
        "vi tri cua {obj} o dau", "cho biet {obj} o phia nao",
        "{obj} dang o ben trai hay ben phai", "{obj} co nam o giua khong",
        "tim vi tri {obj}", "where is the {en}", "location of {en}",
    ]
    for _ in range(420):
        obj = rng.choice(TARGET_OBJS_VN)
        en = rng.choice(en_objs)
        t = rng.choice(loc_tmpls)
        q = rng.choice(prefixes) + t.format(obj=obj, en=en) + rng.choice(suffixes)
        add(q, "LOCATION")

    # 5. OUT_OF_SCOPE (Strong Hard-Negative Traps: attributes of target objects + OOC objects!)
    oos_attr_tmpls = [
        "{obj} nay mau gi", "{obj} co mau gi vay", "{obj} mau trang hay mau den",
        "{obj} nay gia bao nhieu tien", "{obj} mua o dau", "{obj} cua hang nao san xuat",
        "{obj} cua ai vay", "{obj} nang bao nhieu gam", "{obj} lam bang chat lieu gi",
        "{obj} kich thuoc dai bao nhieu cm", "{obj} nay dung de lam gi",
        "{obj} con moi hay cu", "{obj} co dat khong", "{obj} dung duoc bao lau",
        "mat ban lam bang go hay nhua", "hom nay thoi tiet the nao", "ban ten la gi",
        "gia cua {obj} la bao nhieu", "ai da dat {obj} len ban",
    ]
    oos_ooc_tmpls = [
        "co bao nhieu cai {ooc}", "trong anh co {ooc} khong", "{ooc} nam o dau",
        "dem so luong {ooc}", "vi tri {ooc} o ben trai hay phai",
        "co {ooc} nao tren ban khong", "cho hoi {ooc} o dau",
    ]
    for _ in range(480):
        obj = rng.choice(TARGET_OBJS_VN)
        ooc = rng.choice(OOC_OBJS_VN)
        t = rng.choice(oos_attr_tmpls if rng.random() < 0.6 else oos_ooc_tmpls)
        q = rng.choice(prefixes) + t.format(obj=obj, ooc=ooc) + rng.choice(suffixes)
        add(q, "OUT_OF_SCOPE")

    # Deduplicate while preserving distribution
    df_syn = pd.DataFrame(rows, columns=["question", "intent"]).drop_duplicates().reset_index(drop=True)
    return df_syn


def tta_views(q: str, rng: random.Random):
    """3 lightweight text TTA views: original, drop polite filler, drop 1 random non-keyword token."""
    toks = q.split()
    v1 = q
    fillers = {"xin", "cho", "hoi", "minh", "toi", "ban", "nhi", "vay", "a", "hay", "giup"}
    core = [w for w in toks if w not in fillers]
    v2 = " ".join(core) if len(core) >= 2 else q
    if len(toks) >= 5:
        drop_i = rng.randrange(len(toks))
        v3 = " ".join(t for i, t in enumerate(toks) if i != drop_i)
    else:
        v3 = v2
    return [v1, v2, v3]


def main():
    df_btc = pd.read_csv(BTC_DATA / "intent_train.csv")
    df_btc["question"] = df_btc["question"].astype(str).map(normalize_text_c_style)

    # Stratified 80/20 split of BTC official train -> zero leakage against val_btc
    df_btc_tr, df_btc_va = train_test_split(
        df_btc[["question", "intent"]], test_size=0.20, random_state=2026, stratify=df_btc["intent"]
    )
    df_syn = build_synthetic_samples(seed=2026)
    df_syn_tr, df_syn_va = train_test_split(
        df_syn, test_size=0.15, random_state=2026, stratify=df_syn["intent"]
    )

    df_btc_tr.to_csv(DATA_DIR / "train_btc.csv", index=False)
    df_btc_va.to_csv(DATA_DIR / "val_btc.csv", index=False)
    df_syn_tr.to_csv(DATA_DIR / "train_aug.csv", index=False)
    df_syn_va.to_csv(DATA_DIR / "val_hard.csv", index=False)
    print(f"Splits -> train_btc: {len(df_btc_tr)}, val_btc: {len(df_btc_va)}, "
          f"train_aug: {len(df_syn_tr)}, val_hard: {len(df_syn_va)}", flush=True)

    # 5-fold TF-IDF (word 1-3 + char_wb 3-5) Teacher Ensemble + 3-view TTA pseudo-labeling on intent_test.csv
    df_teacher = pd.concat([df_btc_tr, df_syn_tr], ignore_index=True)
    X_all = df_teacher["question"].values
    y_all = df_teacher["intent"].map(INTENT_TO_ID).values

    df_test = pd.read_csv(BTC_DATA / "intent_test.csv")
    test_qs = [normalize_text_c_style(str(x)) for x in df_test["question"].tolist()]

    rng = random.Random(77)
    tta_v1 = [tta_views(q, rng)[0] for q in test_qs]
    tta_v2 = [tta_views(q, rng)[1] for q in test_qs]
    tta_v3 = [tta_views(q, rng)[2] for q in test_qs]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    val_btc_probs = np.zeros((len(df_btc_va), len(INTENTS)), dtype=np.float64)
    val_hard_probs = np.zeros((len(df_syn_va), len(INTENTS)), dtype=np.float64)
    test_probs_tta = np.zeros((len(test_qs), len(INTENTS)), dtype=np.float64)

    for fold, (tr_i, _) in enumerate(skf.split(X_all, y_all)):
        vec_w = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=6000)
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=8000)
        Xw_tr = vec_w.fit_transform(X_all[tr_i])
        Xc_tr = vec_c.fit_transform(X_all[tr_i])
        from scipy.sparse import hstack
        X_tr_sp = hstack([Xw_tr, Xc_tr])

        clf_lr = LogisticRegression(C=4.0, max_iter=500)
        clf_lr.fit(X_tr_sp, y_all[tr_i])
        clf_svc = CalibratedClassifierCV(LinearSVC(C=1.5, random_state=2026 + fold), cv=3)
        clf_svc.fit(X_tr_sp, y_all[tr_i])

        def pred_sp(qs):
            Xsp = hstack([vec_w.transform(qs), vec_c.transform(qs)])
            return 0.55 * clf_lr.predict_proba(Xsp) + 0.45 * clf_svc.predict_proba(Xsp)

        val_btc_probs += pred_sp(df_btc_va["question"].tolist()) / 5.0
        val_hard_probs += pred_sp(df_syn_va["question"].tolist()) / 5.0
        p_t = (pred_sp(tta_v1) + pred_sp(tta_v2) + pred_sp(tta_v3)) / 3.0
        test_probs_tta += p_t / 5.0

    acc_btc = float((val_btc_probs.argmax(axis=1) == df_btc_va["intent"].map(INTENT_TO_ID).values).mean())
    acc_hard = float((val_hard_probs.argmax(axis=1) == df_syn_va["intent"].map(INTENT_TO_ID).values).mean())
    print(f"[Teacher 5-Fold TTA] val_btc Acc={acc_btc:.4f} | val_hard Acc={acc_hard:.4f}", flush=True)

    # Keep high-confidence pseudo-labels (conf >= 0.88)
    pseudo_rows = []
    for q, pr in zip(test_qs, test_probs_tta):
        conf = float(pr.max())
        cid = int(pr.argmax())
        if conf >= 0.88:
            pseudo_rows.append((q, INTENTS[cid], round(conf, 4)))
    df_pseudo = pd.DataFrame(pseudo_rows, columns=["question", "intent", "conf"])
    df_pseudo.to_csv(DATA_DIR / "train_pseudo.csv", index=False)
    print(f"Kept high-conf TTA pseudo-labels: {len(df_pseudo)} / {len(test_qs)} "
          f"({df_pseudo['intent'].value_counts().to_dict()})", flush=True)

    # Build learned vocabulary from train_btc + train_aug + train_pseudo (zero leakage from val!)
    counter = Counter()
    for q in list(df_btc_tr["question"]) + list(df_syn_tr["question"]) + list(df_pseudo["question"]):
        counter.update(q.split())

    # Keep tokens with freq >= 2 up to 640 tokens (id 0=PAD, 1=UNK, 2..=vocab[k])
    vocab = [w for w, c in counter.most_common(640) if c >= 2]
    (DATA_DIR / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    # Also write C arrays vocab.cc / vocab.h to intent_final/artifacts/
    vocab_entries = ",\n".join(f'  "{w}"' for w in vocab)
    (ART_DIR / "vocab.h").write_text(
        "#pragma once\nextern const char *const vocab[];\nextern const int vocab_len;\n",
        encoding="utf-8",
    )
    (ART_DIR / "vocab.cc").write_text(
        f'#include "vocab.h"\nconst char *const vocab[] = {{\n{vocab_entries}\n}};\nconst int vocab_len = {len(vocab)};\n',
        encoding="utf-8",
    )
    print(f"Learned Vocab size: {len(vocab)} words (PAD=0, UNK=1, IDs 2..{len(vocab)+1})", flush=True)


if __name__ == "__main__":
    main()
