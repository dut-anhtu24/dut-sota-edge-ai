"""
Local Web Demo for Edge AI Challenge 2026.
Runs on PC/Laptop without ESP32 hardware:
- Tests Detection (YOLOMicro INT8) & Intent (TextCNN INT8) on local images and laptop webcam.
- Reuses existing functions as blackbox (does not modify main firmware/training scripts).
"""
import sys
import os
import json
import time
import re
import unicodedata
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import cv2
import numpy as np
import tensorflow as tf

REPO_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_DIR / "cv_final" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Import existing decoding function as blackbox
from train_yolo_micro import decode_grid_numpy, CLASSES, NUM_CLASSES, IMG_W, IMG_H

DET_TFLITE_PATH = REPO_DIR / "cv_final" / "artifacts" / "det_model_int8.tflite"
TXT_TFLITE_PATH = REPO_DIR / "intent_final" / "artifacts" / "textcnn_model_int8.tflite"
VOCAB_PATH = REPO_DIR / "datasets" / "intent_final" / "vocab.json"
if not VOCAB_PATH.exists():
    VOCAB_PATH = REPO_DIR / "intent_final" / "data" / "vocab.json"

INTENT_NAMES = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
VN_NAMES = ["chai", "cốc", "điện thoại", "sách", "chuột", "hộp", "xe đồ chơi"]
KW = [
    ["chai"],
    ["coc", "tach", "ly"],
    ["thoai", "smartphone"],
    ["sach"],
    ["chuot"],
    ["hop", "thung"],
    ["xe", "oto"],
]

print("Initializing TFLite Interpreters for Local Web Demo...")
# 1. Detection Interpreter (supports hot auto-reload when new model is trained)
interp_det = None
in_det = out_det = None
in_scale = in_zp = out_scale = out_zp = None
_det_mtime = 0

def get_det_interpreter():
    global interp_det, in_det, out_det, in_scale, in_zp, out_scale, out_zp, _det_mtime
    cur_mtime = DET_TFLITE_PATH.stat().st_mtime if DET_TFLITE_PATH.exists() else 0
    if interp_det is None or cur_mtime != _det_mtime:
        print(f"[RELOAD] Loading Detection TFLite: {DET_TFLITE_PATH.name} (mtime: {cur_mtime})...")
        interp_det = tf.lite.Interpreter(model_path=str(DET_TFLITE_PATH))
        interp_det.allocate_tensors()
        in_det = interp_det.get_input_details()[0]
        out_det = interp_det.get_output_details()[0]
        in_scale, in_zp = in_det["quantization"]
        out_scale, out_zp = out_det["quantization"]
        _det_mtime = cur_mtime
    return interp_det, in_det, out_det, in_scale, in_zp, out_scale, out_zp

get_det_interpreter()

# 2. Intent Interpreter (supports dual-head: intent + target_cls)
interp_txt = tf.lite.Interpreter(model_path=str(TXT_TFLITE_PATH))
interp_txt.allocate_tensors()
in_txt = interp_txt.get_input_details()[0]
txt_outputs = interp_txt.get_output_details()
out_txt_intent = None
out_txt_cls = None
for o in txt_outputs:
    if o["shape"][-1] == len(INTENT_NAMES):
        out_txt_intent = o
    elif o["shape"][-1] == NUM_CLASSES + 1:
        out_txt_cls = o
if out_txt_intent is None:
    out_txt_intent = txt_outputs[0]

# 3. Vocabulary (maps word -> id; 0=PAD, 1=UNK, idx+2 for words in list matching logic.c)
if VOCAB_PATH.exists():
    raw_vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    if isinstance(raw_vocab, list):
        vocab_map = {word: idx + 2 for idx, word in enumerate(raw_vocab)}
    else:
        vocab_map = raw_vocab
else:
    vocab_map = {}


def normalize_vietnamese(text: str) -> str:
    """Normalize Vietnamese text to ASCII lowercase without accents matching logic.c."""
    t = unicodedata.normalize("NFD", text)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.replace("đ", "d").replace("Đ", "D").lower()
    t = re.sub(r"[^a-z0-9_ ]", " ", t)
    return " ".join(t.split())


def tokenize(norm_text: str, seq_len=32) -> np.ndarray:
    tokens = norm_text.split()[:seq_len]
    ids = np.zeros(seq_len, dtype=np.int32)
    for i, tok in enumerate(tokens):
        ids[i] = vocab_map.get(tok, 1)  # 1 = UNK
    return ids[None]


def find_target_class(norm_q: str) -> int:
    tokens = set(norm_q.split())
    for c_id, kw_list in enumerate(KW):
        for kw in kw_list:
            if kw in norm_q:
                # verify word boundary
                pattern = r"(^|\s)" + re.escape(kw) + r"($|\s)"
                if re.search(pattern, norm_q):
                    return c_id
    return -1


def generate_answer(intent_id: int, norm_q: str, detections: list, pred_cls: int = -1) -> str:
    """Replicates exact logic of make_answer_ex() in main/logic.c."""
    intent_name = INTENT_NAMES[intent_id]
    if intent_name == "OUT_OF_SCOPE":
        return "Câu hỏi nằm ngoài phạm vi."

    if intent_name == "LIST":
        seen = set(d["c"] for d in detections)
        if not seen:
            return "Không phát hiện đối tượng nào."
        vn_list = [VN_NAMES[CLASSES.index(c)] for c in CLASSES if c in seen]
        return f"Có {len(vn_list)} loại đối tượng: " + ", ".join(vn_list) + "."

    target_cls = pred_cls if (0 <= pred_cls < NUM_CLASSES) else find_target_class(norm_q)
    if target_cls < 0:
        return "Không xác định được đối tượng trong câu hỏi."

    vn_name = VN_NAMES[target_cls]
    cls_name = CLASSES[target_cls]
    matched = [d for d in detections if d["c"] == cls_name]
    count = len(matched)

    if intent_name == "COUNT":
        return f"Có {count} {vn_name}."
    elif intent_name == "EXIST":
        return f"Có {vn_name} trong ảnh." if count > 0 else f"Không có {vn_name} trong ảnh."
    else:  # LOCATION
        if count == 0:
            return f"Không thấy {vn_name} trong ảnh."
        best = matched[0]  # sorted by confidence
        cx = (best["x1"] + best["x2"]) / 2.0
        pos = "bên trái" if cx < 1.0 / 3.0 else ("ở giữa" if cx < 2.0 / 3.0 else "bên phải")
        return f"{vn_name.capitalize()} nằm {pos}."


def _box_iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def run_inference(rgb_240x320: np.ndarray, question: str, conf_thresh=0.22, nms_iou=0.50, cross_cls_iou=0.65):
    # 1. Detection
    t0 = time.perf_counter()
    i_det, in_d, out_d, in_s, in_z, out_s, out_z = get_det_interpreter()
    rgb01 = rgb_240x320.astype(np.float32) / 255.0
    q_in = np.clip(np.round(rgb01[None] / in_s + in_z), -128, 127).astype(np.int8)
    i_det.set_tensor(in_d["index"], q_in)
    i_det.invoke()
    q_out = i_det.get_tensor(out_d["index"])[0]
    f_out = (q_out.astype(np.float32) - out_z) * out_s
    raw_dets = decode_grid_numpy(f_out, conf_thresh=conf_thresh, nms_iou=nms_iou)
    dt_det = round((time.perf_counter() - t0) * 1000.0, 1)

    candidates = []
    for cls_id, sc, cx, cy, bw, bh in raw_dets:
        x1 = max(0.0, float(cx - bw / 2.0))
        y1 = max(0.0, float(cy - bh / 2.0))
        x2 = min(1.0, float(cx + bw / 2.0))
        y2 = min(1.0, float(cy + bh / 2.0))
        candidates.append({
            "c": CLASSES[cls_id],
            "s": round(float(sc), 3),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "b": [x1, y1, x2, y2],
        })
    candidates.sort(key=lambda d: -d["s"])

    # Class-agnostic overlap suppression (IoU > 0.65 across different classes)
    dets = []
    for d in candidates:
        if all(_box_iou_xyxy(d["b"], k["b"]) <= cross_cls_iou for k in dets):
            dets.append(d)

    # 2. Intent
    t1 = time.perf_counter()
    norm_q = normalize_vietnamese(question)
    if norm_q:
        input_ids = tokenize(norm_q)
        interp_txt.set_tensor(in_txt["index"], input_ids)
        interp_txt.invoke()
        logits_intent = interp_txt.get_tensor(out_txt_intent["index"])[0]
        intent_id = int(np.argmax(logits_intent))
        intent_name = INTENT_NAMES[intent_id]
        pred_cls = -1
        if out_txt_cls is not None:
            logits_cls = interp_txt.get_tensor(out_txt_cls["index"])[0]
            best_c = int(np.argmax(logits_cls))
            if best_c < NUM_CLASSES:
                pred_cls = best_c
        answer = generate_answer(intent_id, norm_q, dets, pred_cls=pred_cls)
    else:
        intent_name = "–"
        answer = "–"
    dt_intent = round((time.perf_counter() - t1) * 1000.0, 1)

    return {
        "ms_det": dt_det,
        "ms_intent": dt_intent,
        "intent": intent_name,
        "answer": answer,
        "dets": dets,
    }


class LocalDemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            html_p = Path(__file__).resolve().parent / "index.html"
            content = html_p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif self.path.startswith("/sample"):
            name = "img_0003.png"
            if "name=" in self.path:
                match = re.search(r"name=([a-zA-Z0-9_\-\.]+)", self.path)
                if match:
                    name = match.group(1)
            img_path = REPO_DIR / "datasets" / "btc" / "test" / "images" / name
            if not img_path.exists():
                img_path = REPO_DIR / "assets" / name
            if img_path.exists():
                content = img_path.read_bytes()
                mime = "image/png" if name.endswith(".png") else "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path.startswith("/run"):
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)

                # Parse conf_thresh if passed in query param, e.g. /run?conf=0.30
                conf_th = 0.22
                if "conf=" in self.path:
                    try:
                        conf_th = float(re.search(r"conf=([0-9\.]+)", self.path).group(1))
                    except Exception:
                        pass

                # Check format:
                # 1. ESP32 exact binary format: first 230400 bytes = raw RGB888, remainder = question string
                if len(body) >= 230400:
                    raw_rgb = body[:230400]
                    raw_q = body[230400:].decode("utf-8", errors="ignore")
                    rgb = np.frombuffer(raw_rgb, dtype=np.uint8).reshape((240, 320, 3))
                    res = run_inference(rgb, raw_q, conf_thresh=conf_th)
                else:
                    # 2. JSON with base64 image or query
                    data = json.loads(body.decode("utf-8"))
                    img_b64 = data.get("image", "")
                    question = data.get("question", "")
                    conf_th = float(data.get("conf_thresh", conf_th))
                    import base64
                    img_bytes = base64.b64decode(img_b64.split(",")[-1])
                    im_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if im_bgr.shape[:2] != (240, 320):
                        im_bgr = cv2.resize(im_bgr, (320, 240), interpolation=cv2.INTER_AREA)
                    im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
                    res = run_inference(im_rgb, question, conf_thresh=conf_th)

                resp_bytes = json.dumps(res, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
            except Exception as e:
                err_bytes = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
        else:
            self.send_response(404)
            self.end_headers()


def main():
    port = int(os.environ.get("PORT", 8080))
    server = ThreadingHTTPServer(("0.0.0.0", port), LocalDemoHandler)
    print("=" * 65)
    print(f"🚀 LOCAL WEB DEMO RUNNING AT: http://localhost:{port}")
    print(f"   - Detection Model : {DET_TFLITE_PATH.name}")
    print(f"   - Intent Model    : {TXT_TFLITE_PATH.name}")
    print(f"   - Supports        : Local image upload & Laptop Webcam live stream")
    print(f"   - Stop server     : Press Ctrl+C in this terminal")
    print("=" * 65)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Local Web Demo server...")
        server.shutdown()


if __name__ == "__main__":
    main()
