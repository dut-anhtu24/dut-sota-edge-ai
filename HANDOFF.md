# HANDOFF — Edge AI Challenge 2026 (Vòng Chung Kết)

Tài liệu bàn giao nhanh để tiếp tục công việc ở phiên chat mới mà không mất ngữ cảnh.

---

## 1. Bối cảnh & Ràng buộc BTC (Vòng Chung Kết)
- **Phần cứng & Giao thức**: ESP32-S3 + camera **OV7670** (góc nhìn cố định, chế độ Wi-Fi Access Point `ESP32S3-INFER` / `192.168.4.1`, không Internet).
- **Giới hạn tham số**: Mỗi model `<= 200,000` params; tổng Detect + Intent `<= 400,000` params.
- **Giới hạn thời gian**: Tối đa **`5,000 ms`** cho cả Detect + Intent + sinh câu trả lời.
- **Chấm điểm & Tiêu chí phân định hòa điểm**:
  1. Tổng điểm 10 câu hỏi (1 điểm/câu).
  2. **Tie-breaker #1**: Detection Precision (`Số vật thể xác định đúng / Tổng số vật thể mô hình xác định`).
  3. **Tie-breaker #2**: Tốc độ suy luận trung bình trên 10 câu hỏi.
- **Nhãn**:
  - Detect (7 lớp): `bottle, cup, phone, book, mouse, box, toy_car`
  - Intent (5 nhãn): `COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE`

---

## 2. Trạng thái Git & Môi trường local
- **Repo**: `D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline`
- **Remote**: `origin` → `https://github.com/dut-anhtu24/dut-sota-edge-ai.git`
- **Commit mới nhất**: `b144788` (`feat: add edge ai challenge final yolo micro qat training notebook and artifacts`), working tree sạch.
- **ESP-IDF v5.3.6** (đã cài sẵn, cổng nạp `COM3`):
  - `IDF_PATH`: `C:\esp\v5.3.6\esp-idf`
  - `IDF_TOOLS_PATH` lúc chạy `export.ps1`: `C:\Espressif`, sau đó đổi sang `C:\Espressif\tools` trước khi gọi `idf.py` (vì `espidf.constraints.v5.3.txt` nằm tại `C:\Espressif\tools\`).
  - Python venv ESP-IDF: `C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe`
- **Python ML env (local)**: Python 3.13, `torch 2.11.0+cu128` (RTX 5050 Laptop GPU 8GB), `tensorflow 2.21.0`, `ultralytics 8.4.215`, `albumentations 2.0.8`. *(Không có `onnx2tf`, `tfmot`, `ai_edge_litert`, `tf_keras`.)*

---

## 3. Phần Computer Vision (Detect) — ĐÃ HOÀN THÀNH & TEST CHIP THẬT
- **Kiến trúc `YOLOMicroESP32`** (`cv_final/scripts/model_yolo_micro.py`):
  - Selective L1-pruned ImageNet `MobileNetV2_V2` (`stem=16, e2=48, e3=96, e4=192`) + `ReLU6` + `SPPF-Light` + `FPN(P3+P4)` → output `[1, 30, 40, 12]` tương thích 100% `main/infer.cc` và `decode_grid()` trong `main/logic.c`.
  - Các kênh Conv/DWConv chia hết cho `16` để kích hoạt SIMD `esp-nn` 1.5.0.
  - Tham số: **112,972** (`56.5%` giới hạn 200K). Kích thước INT8 TFLite / C-array: **205,096 bytes**.
- **Dữ liệu (`D:\CODE\EDGE AI CHALLENGE\Vòng sơ loại\data` + `cv_final/`)**:
  - Giữ nguyên split gốc BTC: `4,800` train + `1,200` held-out val (`Vòng sơ loại/splits/`).
  - `cv_final/data_btc_tta/`: 4-view WBF TTA pseudo-labels cho `4,000` ảnh test vòng loại (`24,607` boxes).
  - `cv_final/data_ext/`: Ảnh thật sạch đã lọc clutter/pile & kiểm duyệt qua `vis_check/` — hiện có **125 `train_ext.txt`** (gồm 12 ảnh đa vật thể) + **49 `val_ext.txt`** (gồm 7 ảnh đa vật thể) + hard negatives nền trống. *(Lưu ý: một số ảnh `cup` đầu tiên có nền hạt cà phê rang; nếu muốn sát bàn thi hơn có thể lọc bỏ và crawl bù ảnh cốc trên mặt bàn gỗ/nhựa rồi fine-tune lại).*
- **Kết quả Pure TFLite INT8 (`eval_report.json`)**:
  - `BTC Clean Val (1,200)`: **mAP@50 = 0.9323**, Precision **0.9666**, Recall **0.8545** (`@0.32`).
  - `BTC OV7670-Simulated Val (1,200)`: **mAP@50 = 0.9283**, Precision **0.9650**, Recall **0.8472** (`@0.32`), `0.0%` FP trên hard negatives.
- **Kết quả chạy trên chip ESP32-S3 thật** (đã test qua `192.168.4.1` với `img_0003.png`):
  - `detection OK | arena dung 1227 / 2048 KB`
  - Thời gian Detect thực tế: **`1,218 ms`** (~1.22s), bắt trúng **đủ cả 7/7 vật thể** (`phone 88%`, `book 87%`, `cup 83% & 39%`, `bottle 79%`, `box 58%`, `mouse 50%`).
- **Notebooks hiện có trong `cv_final/`**:
  - `CV_final_yolo_micro_qat.ipynb` (đã chạy lưu output)
  - `CV_final_yolo_micro_qat_kaggle.ipynb`
  - `train_yolo_micro_plus_local.ipynb` *(file user đang mở gần nhất)*

---

## 4. Phần Intent & Firmware — VIỆC CẦN LÀM TIẾP Ở CHAT MỚI
- **Hiện trạng `main/models/textcnn_model.cc` & `vocab.cc`**:
  - `textcnn_model.cc` hiện có (`51,216 bytes`, `vocab_len = 261`, input `[1, 32] int32`, output `[1, 5] int8`).
  - Dùng 11 ops: `ADD, CONCATENATION, CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, GATHER, LESS, REDUCE_MAX, RESHAPE, SELECT_V2, SOFTMAX`.
  - Đã cập nhật `main/model_config.h` (`RESOLVER_SIZE 18`, thêm `AddSelectV2()`, `AddExpandDims()`, `AddSoftmax()`, `CONF_THRESH 0.32f`) và build lại `build/esp32s3_infer.bin` (`0x153d30` bytes).
- **Vấn đề đã gặp trước đó trên Web UI**:
  - Khi test `"có bao nhiêu cái ly?"`, Detect chạy `1218 ms` nhưng **Intent trả về `-` (`intent 0 ms`)**.
- **Nhiệm vụ tiếp theo đề xuất cho chat mới**:
  1. **Kiểm tra Serial Monitor (`miniterm`)** khi boot & bấm `Run` để xác định `s_txt->AllocateTensors()` hay `s_txt->Invoke()` (hoặc `SELECT_V2`/`TXT_ARENA_KB 128`) đang trả lỗi.
  2. **Tối ưu lại model Intent (`<= 200K` params, ~1–2 ms)**:
     - Loại bỏ `Masking` / `tf.where` gây phát sinh `SELECT_V2`, `LESS`, `EXPAND_DIMS`; dựng TextCNN / Multi-kernel Conv2D thuần Keras (`Embedding -> Reshape -> Conv2D(k=2,3,4)+ReLU6 -> MaxPool2D -> Concatenate -> Dense(5)`) để export INT8 chỉ dùng ~5–6 ops cơ bản cực nhẹ cho TFLite Micro.
     - Tăng cường dữ liệu câu hỏi tiếng Việt không dấu/đồng nghĩa (`ly/cốc`, `vở/sách`, `ô tô/xe`, `thùng/hộp`, `điện thoại/smartphone`) và lớp `OUT_OF_SCOPE`.
  3. **Kiểm tra & bổ sung từ khóa + rule trả lời trong `main/logic.c` (`make_answer()`)** để khớp 100% biến thể câu hỏi của BTC.
  4. *(Tùy chọn CV)*: Cắm **OV7670** (trước đó log báo `0x106 ESP_ERR_NOT_SUPPORTED` do chưa gắn/lỏng cam), chụp ảnh thực tế trên bàn thi hoặc dùng thêm bộ đa vật thể `cv_final/data_ext/` (nhớ dọn ảnh nền hạt cà phê) để tinh chỉnh ngưỡng `CONF_THRESH` tối ưu Precision/Recall.

---

## 5. Lệnh Build / Nạp / Monitor nhanh (PowerShell)
```powershell
# 1. Build firmware (nếu sửa main/ hoặc model)
$env:IDF_PATH = "C:\esp\v5.3.6\esp-idf"
$env:IDF_TOOLS_PATH = "C:\Espressif"
$env:IDF_PYTHON_ENV_PATH = "C:\Espressif\tools\python\v5.3.6\venv"
. "C:\esp\v5.3.6\esp-idf\export.ps1" | Out-Null
$env:IDF_TOOLS_PATH = "C:\Espressif\tools"
cd "D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline"
& "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe" "C:\esp\v5.3.6\esp-idf\tools\idf.py" build

# 2. Nạp thẳng firmware đã build vào COM3 (nhớ thoát miniterm trước bằng Ctrl + ])
cd "D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline\build"
& "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe" -m esptool --chip esp32s3 -p COM3 -b 460800 --before default_reset --after hard_reset write_flash "@flash_args"

# 3. Xem Serial Monitor
& "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe" -m serial.tools.miniterm COM3 115200
```
