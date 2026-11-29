# HƯỚNG DẪN BUILD VÀ NẠP FIRMWARE VÀO KIT THI ĐẤU CHUẨN CỦA BTC
**Cuộc thi: Edge AI Challenge 2026 – Vòng Chung Kết**  
**Đội thi: DUT SOTA EDGE AI**

---

## ⚡ TÓM TẮT THAO TÁC NHANH TẠI BÀN THI (1-CLICK)

Khi giám khảo đưa bộ Kit ESP32-S3 + OV7670 của BTC:
1. Cắm dây cáp Type-C từ Laptop vào cổng **UART** (hoặc cổng USB) của kit BTC.
2. Mở thư mục dự án `D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline`.
3. Chạy file **`erase_and_flash.bat`** (Click đúp chuột hoặc gõ lệnh trong Terminal):
   ```powershell
   .\erase_and_flash.bat
   ```
   *(Script sẽ tự động quét cổng COM, xóa 100% dữ liệu cũ của đội trước và nạp mới toàn bộ firmware chỉ trong ~15 giây)*.
4. Bấm nhẹ nút **`RST` (hoặc `EN`)** trên kit BTC 1 lần.
5. Dùng điện thoại/laptop kết nối vào Wi-Fi: **`ESP32S3-INFER`** $\rightarrow$ Truy cập trình duyệt vào **`http://192.168.4.1/`** để kiểm tra hoạt động.

---

## 🛠️ CHI TIẾT CÁC LỆNH TERMINAL THỦ CÔNG

Nếu Giám khảo yêu cầu thực hiện từng bước bằng dòng lệnh trên Terminal (PowerShell / Command Prompt):

### Bước 1: Kiểm tra cổng COM nhận diện kit BTC
Mở PowerShell và chạy:
```powershell
Get-PnpDevice -Class Ports | Where-Object { $_.Status -eq "OK" }
```
*Kết quả sẽ hiển thị cổng COM của kit (thường là `COM3` hoặc `COM4`).*

---

### Bước 2: Xóa sạch toàn bộ dữ liệu cũ trong Flash (Erase Flash)
> **Cực kỳ quan trọng:** Đảm bảo kit không còn dính phân vùng, cấu hình Wi-Fi NVS hoặc code của đội thi trước đó.

* **Cách dùng Script tự động:**
  ```powershell
  .\erase_flash.ps1
  ```
* **Hoặc câu lệnh esptool trực tiếp (thay `COM4` bằng cổng thực tế):**
  ```powershell
  C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe -m esptool --chip esp32s3 -p COM4 erase_flash
  ```
*Thời gian chạy: khoảng 5 giây. Khi màn hình hiện `Chip erase completed successfully` là hoàn tất.*

---

### Bước 3: Biên dịch Firmware (Build) - Nếu Giám khảo yêu cầu re-build trước mặt
Chạy lệnh:
```powershell
.\run_build.ps1
```
*(Script sẽ thiết lập biến môi trường ESP-IDF v5.3.6 và dùng Ninja biên dịch ra 3 file: `bootloader.bin`, `partition-table.bin`, `esp32s3_infer.bin`)*.

---

### Bước 4: Nạp toàn bộ Firmware vào Kit BTC (Flash)
* **Cách dùng Script tự động (Tự nhận diện cổng và flash size):**
  ```powershell
  .\flash_esp.ps1
  ```
  *(Nếu muốn vừa xóa flash vừa nạp trong 1 lệnh duy nhất: `.\flash_esp.ps1 -Erase`)*

* **Hoặc câu lệnh esptool trực tiếp (thay `COM4` bằng cổng thực tế):**
  ```powershell
  cd build
  C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe -m esptool --chip esp32s3 -p COM4 -b 460800 --before default_reset --after hard_reset write_flash --flash_mode dio --flash_size detect --flash_freq 80m 0x0 bootloader/bootloader.bin 0x8000 partition_table/partition-table.bin 0x10000 esp32s3_infer.bin
  ```

---

## 📋 THÔNG SỐ KỸ THUẬT FIRMWARE THI ĐẤU

| Thành phần | Địa chỉ Flash | File tương ứng | Mô tả chức năng |
| :--- | :---: | :--- | :--- |
| **Bootloader** | `0x0000` | `build/bootloader/bootloader.bin` | Khởi tạo phần cứng ESP32-S3, PSRAM 8MB |
| **Partition Table** | `0x8000` | `build/partition_table/partition-table.bin` | Phân vùng 3MB Flash Factory App |
| **Main App & Models** | `0x10000` | `build/esp32s3_infer.bin` | Driver OV7670 + Web Server + YOLO Micro INT8 + Dual-Head TextCNN INT8 |

---

## ❓ XỬ LÝ SỰ CỐ NHANH TẠI BÀN THI

1. **Không nhận diện được cổng COM khi cắm cáp:**
   * Kiểm tra dây cáp đã cắm chắc chưa (nên dùng dây cáp dữ liệu Type-C chất lượng tốt).
   * Chuyển sang cắm cổng Type-C còn lại trên bo mạch (đổi giữa cổng `UART` và `USB`).
   * Rút ra cắm lại và chạy lại lệnh kiểm tra cổng COM.

2. **Nạp xong nhưng không thấy phát sóng Wi-Fi `ESP32S3-INFER`:**
   * Khi cắm qua cổng Native USB (`COM4`), chip thường ở trạng thái CDC Stub sau khi nạp.
   * **Cách giải quyết:** Bấm **1 lần nút vật lý `RST` (hoặc `EN`)** trên bo mạch để chip reboot vào application. Đợi 3 giây Wi-Fi sẽ xuất hiện.

3. **Camera bị tối hoặc không lên hình:**
   * Kiểm tra module camera OV7670 đã cắm chặt vào hàng rào cắm trên bo mạch chưa.
   * Truy cập web `http://192.168.4.1/`, bấm nút **Stream** để khởi động luồng truyền camera.
