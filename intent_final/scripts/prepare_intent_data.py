"""
Prepare Final-Round Dual-Head Intent + Target-Class Dataset:
- Head 1 (intent): 5 classes (COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE)
- Head 2 (target_cls): 8 classes (bottle, cup, phone, book, mouse, box, toy_car, NONE)

Pipeline:
1. Stratified 80/20 split of BTC `intent_train.csv` -> `train_btc.csv` (4,800) & `val_btc.csv` (1,200).
2. Generate diverse Vietnamese (unaccented ASCII matching logic.c normalize_text) + English
   paraphrase augmentations, multi-object distractor queries, and hard-negative homonym/attribute
   OUT_OF_SCOPE traps -> `train_aug.csv` & `val_hard.csv`.
3. 5-fold TF-IDF + Logistic/LinearSVC teacher ensemble with 3-view text TTA on `intent_test.csv` (4,000)
   to harvest high-confidence (`>= 0.88`) pseudo-labels -> `train_pseudo.csv`.
4. Build data-driven learned vocabulary (`vocab.json`, `vocab.cc`, `vocab.h`) synced to SEQ_LEN=32.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

REPO_DIR = Path(__file__).resolve().parents[2]
BTC_DATA = REPO_DIR / "data"
OUT_DIR = REPO_DIR / "intent_final"
DATA_DIR = REPO_DIR / "datasets" / "intent_final"
ART_DIR = OUT_DIR / "artifacts"
for d in (DATA_DIR, ART_DIR):
    d.mkdir(parents=True, exist_ok=True)

INTENTS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
INTENT_TO_ID = {k: i for i, k in enumerate(INTENTS)}

TARGET_CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car", "NONE"]
CLS_TO_ID = {k: i for i, k in enumerate(TARGET_CLASSES)}
NONE_CLS_ID = CLS_TO_ID["NONE"]
SEQ_LEN = 32

# Mapping from class_id -> diverse surface forms (VN unaccented + EN)
CLASS_PHRASES = {
    0: ["chai", "chai nuoc", "chai nhua", "binh nuoc", "chai thuy tinh", "bottle", "bottles"],
    1: ["coc", "cai coc", "coc uong nuoc", "ly", "cai ly", "ly nuoc", "tach", "cai tach", "cup", "cups", "mug"],
    2: ["dien thoai", "dien thoai di dong", "di dong", "smartphone", "iphone", "may dien thoai", "phone", "phones"],
    3: ["sach", "quyen sach", "cuon sach", "tap sach", "quyen vo", "vo", "book", "books"],
    4: ["chuot", "con chuot", "chuot may tinh", "chuot khong day", "mouse", "mice"],
    5: ["hop", "cai hop", "hop giay", "hop carton", "thung", "thung giay", "thung carton", "box", "boxes"],
    6: ["xe do choi", "o to do choi", "oto do choi", "xe hoi do choi", "xe o to", "o to", "oto", "mo hinh xe", "xe hoi", "toy car", "toy cars", "car"],
}

OOC_OBJS_VN = [
    "remote", "dieu khien", "chia khoa", "laptop", "may tinh xach tay",
    "ban phim", "tai nghe", "kinh mat", "cay but", "but bi", "cai bat",
    "cai dia", "cai thia", "dong ho", "tui xach", "ba lo", "binh hoa",
    "quat", "den ban", "goi", "cai ghe", "cai ban", "qua tao", "banh mi",
    "cay xanh", "xe dap", "may anh", "loa bluetooth",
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


# Ordered from most specific phrases to single tokens for accurate BTC labeling
_PHRASE_TO_CLS = [
    ("toy car", 6), ("toy cars", 6), ("toy_car", 6), ("xe do choi", 6), ("o to do choi", 6),
    ("oto do choi", 6), ("xe hoi do choi", 6), ("mo hinh xe", 6), ("xe o to", 6), ("o to", 6),
    ("xe hoi", 6), ("oto", 6), ("car", 6), ("cars", 6), ("xe", 6),
    ("dien thoai di dong", 2), ("dien thoai", 2), ("smartphone", 2), ("di dong", 2),
    ("iphone", 2), ("thoai", 2), ("phone", 2), ("phones", 2),
    ("chai nuoc", 0), ("chai nhua", 0), ("binh nuoc", 0), ("chai", 0), ("bottle", 0), ("bottles", 0),
    ("coc uong nuoc", 1), ("cai coc", 1), ("cai ly", 1), ("coc", 1), ("tach", 1), ("ly", 1),
    ("cup", 1), ("cups", 1), ("mug", 1),
    ("quyen sach", 3), ("cuon sach", 3), ("sach", 3), ("quyen vo", 3), ("vo", 3), ("book", 3), ("books", 3),
    ("chuot may tinh", 4), ("con chuot", 4), ("chuot", 4), ("mouse", 4), ("mice", 4),
    ("thung giay", 5), ("hop giay", 5), ("hop carton", 5), ("thung", 5), ("hop", 5),
    ("box", 5), ("boxes", 5),
]


def infer_target_class(norm_q: str, intent: str) -> int:
    if intent in ("LIST", "OUT_OF_SCOPE"):
        return NONE_CLS_ID
    padded = f" {norm_q} "
    for phrase, cid in _PHRASE_TO_CLS:
        if f" {phrase} " in padded:
            return cid
    return NONE_CLS_ID


def build_synthetic_samples(seed=2026):
    rng = random.Random(seed)
    rows = []

    prefixes = [
        "", "cho hoi ", "xin hoi ", "cho minh hoi ", "cho toi hoi ",
        "ban oi ", "ad oi ", "giup minh ", "hay cho biet ", "vui long cho biet ",
        "cho biet ", "xem giup ", "kiem tra giup ",
    ]
    suffixes = [
        "", " vay", " nhi", " a", " trong anh", " trong khung hinh",
        " trong hinh nay", " tren ban", " giup minh", " trong buc anh", " khong",
    ]

    def add(q, intent, target_cls):
        nq = normalize_text_c_style(q)
        if nq:
            rows.append((nq, intent, int(target_cls)))

    # 1. COUNT (single object + English)
    count_vn = [
        "co bao nhieu {obj}", "co may {obj}", "dem so luong {obj}", "dem giup {obj}",
        "tong cong co may {obj}", "trong anh co may {obj}", "co tat ca bao nhieu {obj}",
        "so luong {obj} la bao nhieu", "dem xem co may {obj}", "bao nhieu {obj}",
        "hay dem so {obj} trong hinh", "co duoc may {obj}", "dem ho minh xem co may {obj}",
    ]
    count_en = [
        "how many {en} are there", "count {en}", "number of {en} in the image",
        "how many {en} can you see", "total {en}",
    ]
    for _ in range(1100):
        cid = rng.randrange(7)
        vn_choices = [p for p in CLASS_PHRASES[cid] if p not in ("bottle", "bottles", "cup", "cups", "mug", "phone", "phones", "book", "books", "mouse", "mice", "box", "boxes", "toy car", "toy cars", "car")]
        en_choices = [p for p in CLASS_PHRASES[cid] if p not in vn_choices]
        if rng.random() < 0.18 and en_choices:
            q = rng.choice(count_en).format(en=rng.choice(en_choices))
        else:
            q = rng.choice(prefixes) + rng.choice(count_vn).format(obj=rng.choice(vn_choices)) + rng.choice(suffixes[:-1])
        add(q, "COUNT", cid)

    # 2. EXIST (single object + English + ko/k)
    exist_vn = [
        "co {obj} khong", "co {obj} nao khong", "trong hinh co {obj} khong",
        "co thay {obj} nao o day khong", "co xuat hien {obj} khong",
        "co {obj} khong vay", "co {obj} ko", "trong anh co {obj} ko",
        "co {obj} k", "co nhin thay {obj} trong anh khong", "co {obj} tren ban khong",
        "lieu co {obj} nao trong khung hinh khong",
    ]
    exist_en = [
        "is there any {en}", "does the image have {en}", "can you see a {en}",
        "are there {en} in the picture",
    ]
    for _ in range(1100):
        cid = rng.randrange(7)
        vn_choices = [p for p in CLASS_PHRASES[cid] if p not in ("bottle", "bottles", "cup", "cups", "mug", "phone", "phones", "book", "books", "mouse", "mice", "box", "boxes", "toy car", "toy cars", "car")]
        en_choices = [p for p in CLASS_PHRASES[cid] if p not in vn_choices]
        if rng.random() < 0.18 and en_choices:
            q = rng.choice(exist_en).format(en=rng.choice(en_choices))
        else:
            t = rng.choice(exist_vn)
            q = rng.choice(prefixes) + t.format(obj=rng.choice(vn_choices))
        add(q, "EXIST", cid)

    # 3. LIST (target_cls = NONE)
    list_tmpls = [
        "liet ke cac vat the", "liet ke nhung mon do co trong anh",
        "co nhung vat gi trong hinh", "co nhung do vat nao",
        "trong anh co gi", "co nhung gi tren ban", "ke ten cac do vat",
        "co bao nhieu loai vat the khac nhau", "co nhung nhom do vat nao",
        "nhan dien tat ca vat the", "list all objects", "what objects are in the image",
        "what is on the table", "co may loai do vat", "tong cong co may nhom mon do",
        "trong buc anh nay co nhung loai do vat gi", "hay ke ten tat ca do vat",
        "anh nay chup nhung thu gi", "co nhung mon gi trong khung hinh",
        "cho biet danh sach cac vat the trong anh",
    ]
    for _ in range(900):
        t = rng.choice(list_tmpls)
        q = rng.choice(prefixes) + t + rng.choice(suffixes[:-1])
        add(q, "LIST", NONE_CLS_ID)

    # 4. LOCATION (single object + English)
    loc_vn = [
        "{obj} nam o dau", "{obj} o vi tri nao", "{obj} o ben trai giua hay phai",
        "vi tri cua {obj} o dau", "cho biet {obj} o phia nao",
        "{obj} dang o ben trai hay ben phai", "{obj} co nam o giua khong",
        "tim vi tri {obj}", "theo chieu ngang {obj} o dau",
        "{obj} nam ben trai chinh giua hay ben phai", "chi ra vi tri cua {obj}",
    ]
    loc_en = [
        "where is the {en}", "location of {en}", "find the {en} position",
        "is the {en} on the left or right",
    ]
    for _ in range(1100):
        cid = rng.randrange(7)
        vn_choices = [p for p in CLASS_PHRASES[cid] if p not in ("bottle", "bottles", "cup", "cups", "mug", "phone", "phones", "book", "books", "mouse", "mice", "box", "boxes", "toy car", "toy cars", "car")]
        en_choices = [p for p in CLASS_PHRASES[cid] if p not in vn_choices]
        if rng.random() < 0.18 and en_choices:
            q = rng.choice(loc_en).format(en=rng.choice(en_choices))
        else:
            q = rng.choice(prefixes) + rng.choice(loc_vn).format(obj=rng.choice(vn_choices)) + rng.choice(suffixes[:-1])
        add(q, "LOCATION", cid)

    # 5. MULTI-OBJECT DISTRACTOR QUERIES (focus on queried target_cls, ignoring distractor!)
    multi_count = [
        "ben canh {d} co bao nhieu {t}",
        "ngoai {d} ra thi trong anh co may {t}",
        "tren ban co {d} vay co bao nhieu {t}",
        "o phia sau {d} dem duoc may {t}",
    ]
    multi_exist = [
        "ben canh {d} co {t} khong",
        "ngoai {d} ra co thay {t} nao khong",
        "gan {d} co xuat hien {t} khong",
    ]
    multi_loc = [
        "so voi {d} thi {t} nam o ben trai giua hay phai",
        "bo qua {d} cho hoi {t} nam o dau",
        "ben canh {d} co {t} vay {t} o vi tri nao",
    ]
    for _ in range(700):
        t_cid, d_cid = rng.sample(range(7), 2)
        t_obj = rng.choice(CLASS_PHRASES[t_cid][:4])
        d_obj = rng.choice(CLASS_PHRASES[d_cid][:4])
        r = rng.random()
        if r < 0.34:
            q = rng.choice(prefixes) + rng.choice(multi_count).format(t=t_obj, d=d_obj)
            add(q, "COUNT", t_cid)
        elif r < 0.67:
            q = rng.choice(prefixes) + rng.choice(multi_exist).format(t=t_obj, d=d_obj)
            add(q, "EXIST", t_cid)
        else:
            q = rng.choice(prefixes) + rng.choice(multi_loc).format(t=t_obj, d=d_obj)
            add(q, "LOCATION", t_cid)

    # 6. OUT_OF_SCOPE (attribute traps, OOC objects, AND Vietnamese homonym traps!)
    oos_attr_tmpls = [
        "{obj} nay mau gi", "{obj} co mau gi vay", "{obj} mau trang hay mau den",
        "{obj} nay gia bao nhieu tien", "{obj} mua o dau", "{obj} cua hang nao san xuat",
        "{obj} cua ai vay", "{obj} nang bao nhieu gam", "{obj} lam bang chat lieu gi",
        "{obj} kich thuoc dai bao nhieu cm", "{obj} nay dung de lam gi",
        "{obj} con moi hay cu", "{obj} co dat khong", "{obj} dung duoc bao lau",
        "gia cua {obj} la bao nhieu", "ai da dat {obj} len ban",
        "{obj} nay dung de uong tra hay ca phe", "{obj} nay thuong hieu gi",
    ]
    oos_ooc_tmpls = [
        "co bao nhieu cai {ooc}", "trong anh co {ooc} khong", "{ooc} nam o dau",
        "dem so luong {ooc}", "vi tri {ooc} o ben trai hay phai",
        "co {ooc} nao tren ban khong", "cho hoi {ooc} o dau",
    ]
    oos_homonym_traps = [
        "ban co thay can phong nay sach se khong",
        "cho hoi muc gia nay co hop ly khong",
        "ly do vi sao anh bi mo vay",
        "hom nay troi co mua khong",
        "mat ban lam bang go hay nhua",
        "ban ten la gi va co the hat khong",
        "phong nay la phong khach hay phong ngu",
        "cho hoi toi dang o dau tren ban do",
        "xe dap cua toi de o ngoai san phai khong",
        "co hop ly khong khi dat den o day",
        "mat ban sach se qua nhi",
        "ly ca phe nay ngon khong",
    ]
    for _ in range(1200):
        r = rng.random()
        if r < 0.45:
            cid = rng.randrange(7)
            obj = rng.choice(CLASS_PHRASES[cid][:4])
            q = rng.choice(prefixes) + rng.choice(oos_attr_tmpls).format(obj=obj) + rng.choice(suffixes[:-1])
        elif r < 0.80:
            ooc = rng.choice(OOC_OBJS_VN)
            q = rng.choice(prefixes) + rng.choice(oos_ooc_tmpls).format(ooc=ooc) + rng.choice(suffixes[:-1])
        else:
            q = rng.choice(prefixes) + rng.choice(oos_homonym_traps)
        add(q, "OUT_OF_SCOPE", NONE_CLS_ID)

    df_syn = pd.DataFrame(rows, columns=["question", "intent", "target_cls"]).drop_duplicates().reset_index(drop=True)
    return df_syn


def tta_views(q: str, rng: random.Random):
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
    df_btc["target_cls"] = [infer_target_class(q, it) for q, it in zip(df_btc["question"], df_btc["intent"])]

    # Check if any COUNT/EXIST/LOCATION in BTC missed target_cls
    need_cls = df_btc["intent"].isin(["COUNT", "EXIST", "LOCATION"])
    missed = df_btc[need_cls & (df_btc["target_cls"] == NONE_CLS_ID)]
    print(f"BTC intent_train: {len(df_btc)} rows | Unresolved target_cls in COUNT/EXIST/LOCATION: {len(missed)}")
    if len(missed) > 0:
        print(missed.head(5))

    df_btc_tr, df_btc_va = train_test_split(
        df_btc[["question", "intent", "target_cls"]],
        test_size=0.20,
        random_state=2026,
        stratify=df_btc["intent"],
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

    # 5-fold TF-IDF Teacher Ensemble + 3-view TTA pseudo-labeling on intent_test.csv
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
        vec_w = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=7000)
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=9000)
        X_tr_sp = hstack([vec_w.fit_transform(X_all[tr_i]), vec_c.fit_transform(X_all[tr_i])])

        clf_lr = LogisticRegression(C=4.0, max_iter=500)
        clf_lr.fit(X_tr_sp, y_all[tr_i])
        clf_svc = CalibratedClassifierCV(LinearSVC(C=1.5, random_state=2026 + fold), cv=3)
        clf_svc.fit(X_tr_sp, y_all[tr_i])

        def pred_sp(qs):
            Xsp = hstack([vec_w.transform(qs), vec_c.transform(qs)])
            return 0.55 * clf_lr.predict_proba(Xsp) + 0.45 * clf_svc.predict_proba(Xsp)

        val_btc_probs += pred_sp(df_btc_va["question"].tolist()) / 5.0
        val_hard_probs += pred_sp(df_syn_va["question"].tolist()) / 5.0
        test_probs_tta += ((pred_sp(tta_v1) + pred_sp(tta_v2) + pred_sp(tta_v3)) / 3.0) / 5.0

    acc_btc = float((val_btc_probs.argmax(axis=1) == df_btc_va["intent"].map(INTENT_TO_ID).values).mean())
    acc_hard = float((val_hard_probs.argmax(axis=1) == df_syn_va["intent"].map(INTENT_TO_ID).values).mean())
    print(f"[Teacher 5-Fold TTA] val_btc Acc={acc_btc:.4f} | val_hard Acc={acc_hard:.4f}", flush=True)

    pseudo_rows = []
    for q, pr in zip(test_qs, test_probs_tta):
        conf = float(pr.max())
        cid = int(pr.argmax())
        if conf >= 0.88:
            it_name = INTENTS[cid]
            t_cls = infer_target_class(q, it_name)
            # Only keep pseudo samples that have consistent target_cls
            if it_name in ("LIST", "OUT_OF_SCOPE") or t_cls != NONE_CLS_ID:
                pseudo_rows.append((q, it_name, t_cls, round(conf, 4)))
    df_pseudo = pd.DataFrame(pseudo_rows, columns=["question", "intent", "target_cls", "conf"])
    df_pseudo.to_csv(DATA_DIR / "train_pseudo.csv", index=False)
    print(f"Kept high-conf TTA pseudo-labels: {len(df_pseudo)} / {len(test_qs)} "
          f"({df_pseudo['intent'].value_counts().to_dict()})", flush=True)

    # Build learned vocabulary up to 520 tokens (freq >= 2) -> keeps model < 140K params
    counter = Counter()
    for q in list(df_btc_tr["question"]) + list(df_syn_tr["question"]) + list(df_pseudo["question"]):
        counter.update(q.split())

    vocab = [w for w, c in counter.most_common(520) if c >= 2]
    (DATA_DIR / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")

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
