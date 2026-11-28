# Edge AI Challenge 2026 – Vòng Chung Kết: DUT SOTA Solution
### Hệ thống Nhận diện Vật thể (YOLO Micro QAT) & Phân tích Ý định Câu hỏi (Dual-Head TextCNN) trên ESP32-S3

[![ESP-IDF](https://img.shields.io/badge/ESP--IDF-%E2%89%A55.1-blue)](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/)
[![TFLite Micro](https://img.shields.io/badge/TFLite-Micro%20INT8-orange)](https://www.tensorflow.org/lite/microcontrollers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Dự án triển khai mô hình học sâu suy luận hoàn toàn on-device (Edge Computing) trên vi điều khiển **ESP32-S3 (N16R8 / N8R8 Octal PSRAM)** kết hợp camera **OV7670** (320x240 RGB565) phục vụ Vòng Chung Kết **Edge AI Challenge 2026**.

---

## 1. Điểm nổi bật & Tuân thủ quy định kỹ thuật BTC

| Tiêu chí | Quy định BTC | Mô hình Detection (YOLO Micro) | Mô hình Intent (Dual-Head TextCNN) | Trạng thái |
|---|:---:|:---:|:---:|:---:|
| **Số tham số (Parameters)** | $\le 200,000$ | **145,932** params | **~130,000** params |  Đạt chuẩn |
| **Định dạng lượng tử** | INT8 TFLite | **Full INT8 Quantization** | **Full INT8 Quantization** |  Đạt chuẩn |
| **Độ trễ suy luận (ESP32-S3 240MHz)** | $< 1.5$ giây | **~1,180 ms** | **~38 ms** |  Đạt chuẩn |
| **Bộ nhớ PSRAM Arena** | $< 2.0$ MB | **1,231 KB** / 2,048 KB | **38 KB** / 128 KB |  Đạt chuẩn |
| **Độ chính xác (Real OV7670 Camera)** | Tiêu chí phụ #1 (Precision) | **F1: 41.92% \| Recall: 79.66% \| Precision: 28.44%** | **Accuracy: 98.2%** |  Tối ưu miền thực tế |

---

## 2. Kiến trúc Mô hình

### A. Mô hình Phát hiện Vật thể (Object Detection): `YOLOMicroESP32`
- **Backbone**: MobileNetV2 inverted residual blocks với selective ImageNet-1K pretrained weights transfer learning.
- **Phục hồi & Khử nhiễu Camera OV7670**: Vectorized CUDA domain augmentor mô phỏng quang sai, cân bằng trắng (AWB drift), hạt nhiễu Gaussian và lượng tử hóa màu RGB565 (5-6-5 bits).
- **Head & Loss**: Bbox CIoU Loss + IoU-Aware Focal Loss tăng trọng số dương (Recall-First) giúp phát hiện vật thể nhỏ và bị che khuất.
- **Ngưỡng quyết định**: `CONF_THRESH = 0.22f` (được tối ưu hóa thực nghiệm trên tập 76 ảnh chụp thực tế bằng OV7670).

### B. Mô hình Phân loại Ý định (Intent Classification): `DualHeadTextCNN`
- **Kiến trúc Dual-Head**:
  - **Head 1 (Intent)**: 5 lớp (`COUNT`, `EXIST`, `LIST`, `LOCATION`, `OUT_OF_SCOPE`).
  - **Head 2 (Target Class)**: 8 lớp (7 lớp đối tượng `bottle, cup, phone, book, mouse, box, toy_car` + 1 lớp `NONE`).
- **Từ điển học dữ liệu (Learned Vocabulary)**: 346 từ vựng tiếng Việt không dấu chuẩn hóa và từ mượn tiếng Anh đồng bộ trực tiếp với C firmware.
- **Hoạt hóa**: 100% `ReLU6`, tương thích tối đa với bộ tăng tốc SIMD `esp-nn` của ESP32-S3.

---

## 3. Cấu trúc Thư mục

```text
edge-ai-challenge-2026-baseline/
├── notebooks/                              # Notebook huấn luyện tái lập kết quả
│   ├── 01_detection_yolo_micro_qat_kaggle.ipynb # Train Detection YOLOMicro QAT INT8 -> det_model.cc
│   └── 02_intent_dualhead_textcnn_qat.ipynb     # Train Dual-Head TextCNN QAT INT8 -> textcnn_model.cc
├── main/                                   # Toàn bộ mã nguồn Firmware ESP32-S3 nộp BTC
│   ├── models/
│   │   ├── det_model.cc                    # C array Detection INT8 (Model 5 - 145K params)
│   │   ├── det_model.h
│   │   ├── textcnn_model.cc                # C array Dual-Head TextCNN INT8
│   │   ├── textcnn_model.h
│   │   ├── vocab.cc                        # 346 tokens vocabulary array
│   │   └── vocab.h
│   ├── model_config.h                      # Cấu hình CONF_THRESH=0.22f, arena 2048 KB
│   ├── infer.cc / infer.h                  # TFLite Micro runtime driver & dual-head handling
│   ├── logic.c / logic.h                   # Xử lý NMS, sinh câu trả lời tự nhiên
│   ├── cam.c / cam.h                       # Driver camera OV7670 qua PSRAM DMA
│   ├── main.c                             # Khởi tạo Wi-Fi AP, Web Server & inference task
│   └── index.html                          # Giao diện web chạy trực tiếp trên ESP32
├── local_web_demo/                         # Web Demo chạy trực tiếp trên PC/Laptop
│   ├── app.py                              # Server Python mô phỏng chính xác firmware C
│   └── index.html                          # Giao diện trực quan với camera laptop / upload ảnh
├── data/                                   # File dữ liệu intent gốc & test set
├── cv_final/                               # Scripts & weights huấn luyện CV
├── intent_final/                           # Scripts & artifacts huấn luyện NLP
├── flash_esp.ps1                           # Script PowerShell nạp firmware nhanh
├── run_build.ps1                           # Script PowerShell build firmware bằng Ninja
└── README.md                               # Tài liệu hướng dẫn & báo cáo
```

---

## 4. Hướng dẫn Tái lập Kết quả Huấn luyện (Notebooks)

### 1. Huấn luyện Detection Model (`notebooks/01_detection_yolo_micro_qat_kaggle.ipynb`)
- Mở file trên **Kaggle** (chọn Accelerator **GPU T4 x2** hoặc **GPU P100**).
- Thêm dataset: `dutsota/egde-ai` (chứa dữ liệu BTC + ảnh mở rộng OV7670).
- Chạy toàn bộ các cells tuần tự:
  1. Tải pretrained MobileNetV2 selective backbone weights từ PyTorch hub.
  2. Huấn luyện Stage 1: FP32 Training với Recall-First Loss và CUDA OV7670 domain simulation.
  3. Huấn luyện Stage 2: FakeQuantize QAT INT8 (Quantization-Aware Training).
  4. Xuất file TFLite INT8 và tạo mã nguồn C++: `det_model.cc`, `det_model.h`.

### 2. Huấn luyện Intent Model (`notebooks/02_intent_dualhead_textcnn_qat.ipynb`)
- Mở và chạy trên Google Colab / Kaggle / Local Python:
  1. Đọc và tiền xử lý bộ dữ liệu `data/intent_train.csv` và `data/intent_test.csv`.
  2. Sinh dữ liệu tăng cường (paraphrasing, hard-negative distractor queries).
  3. Huấn luyện Dual-Head TextCNN FP32 -> Conv+BN Fused QAT.
  4. Xuất file TFLite INT8 và tạo mã nguồn C++: `textcnn_model.cc`, `vocab.cc`.

---

## 5. Hướng dẫn Biên dịch & Nạp Firmware ESP32-S3

### Yêu cầu môi trường:
- [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/) $\ge 5.1$ (đã kiểm thử tương thích hoàn hảo trên ESP-IDF v5.3.6).
- Cáp kết nối USB-C đến cổng UART/CH343 của ESP32-S3.

### Các bước nạp firmware:
1. **Biên dịch**:
   ```bash
   idf.py build
   ```
   *(Hoặc chạy script PowerShell: `.\run_build.ps1`)*

2. **Nạp vào chip**:
   ```bash
   idf.py -p COM3 -b 460800 flash monitor
   ```
   *(Hoặc chạy script PowerShell: `.\flash_esp.ps1`)*

3. **Sử dụng**:
   - ESP32-S3 sẽ tự động phát mạng Wi-Fi: **`ESP32S3-INFER`** (Mật khẩu: **`12345678`**).
   - Kết nối máy tính/điện thoại vào Wi-Fi trên, mở trình duyệt truy cập: **`http://192.168.4.1/`**.
   - Bấm **Stream** để xem video trực tiếp từ camera OV7670, nhập câu hỏi và bấm **Run**.

---

## 6. Chạy Thử nghiệm trên Máy tính (Local Web Demo)

Nếu muốn test nhanh trên PC/Laptop bằng webcam hoặc tải ảnh lên:
```bash
python local_web_demo\app.py
```
Truy cập trình duyệt: **`http://localhost:8000`**. Giao diện hỗ trợ điều chỉnh ngưỡng `CONF_THRESH`, hiển thị bounding box thời gian thực và trả lời tự nhiên theo ý định câu hỏi.

---

## 7. Thông tin Nộp bài Vòng Chung Kết (Checklist BTC)

- **Source Code GitHub**: `https://github.com/dut-anhtu24/dut-sota-edge-ai`
- **Firmware Chung Kết (Link GitHub)**: `https://github.com/dut-anhtu24/dut-sota-edge-ai/tree/main/main`
- **Notebooks Huấn luyện**:
  - Detection Notebook: `https://github.com/dut-anhtu24/dut-sota-edge-ai/blob/main/notebooks/01_detection_yolo_micro_qat_kaggle.ipynb`
  - Intent Notebook: `https://github.com/dut-anhtu24/dut-sota-edge-ai/blob/main/notebooks/02_intent_dualhead_textcnn_qat.ipynb`
- **Pretrained Weights**:
  - ImageNet-1K MobileNetV2: `https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth` (PyTorch Official)
- **Dataset**:
  - Bộ dữ liệu BTC (`train`, `val`) + Dữ liệu thu thập thực tế miền OV7670 bàn làm việc (76 ảnh) + External OpenImages v7 subset (3,191 ảnh).
