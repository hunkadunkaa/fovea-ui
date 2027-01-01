# Fovea UI — Figma Local AI Heatmap Plugin

> **Note:** The plugin UI and documentation are currently available in **Vietnamese** only.

Plugin Figma phân tích **bản đồ nhiệt ánh nhìn (Visual Attention Heatmap)**, **so sánh A/B** và **mô phỏng khả năng tiếp cận** — chạy **100% cục bộ trên máy (On-Device WASM)**, không cần cài server, không gửi hình ảnh thiết kế ra bên ngoài.

## Tính năng nổi bật

- **100% Offline & Bảo mật thiết kế**: Chạy trực tiếp mô hình AI (`.onnx`) trên trình duyệt Figma qua `onnxruntime-web` (Web Worker chạy nền, không đơ canvas).
- **Dual AI Model (`UniSal + MSI-Net UEyes`)**: Kết hợp AI chuyên giao diện Mobile UI (tập dữ liệu UEyes) và AI thị giác tự nhiên (hình ảnh, khuôn mặt) trong 1 file `.onnx` duy nhất ([hunkadunkaa/heatmap-models](https://huggingface.co/hunkadunkaa/heatmap-models)).
- **2 chế độ chuyên biệt**:
  - **Màn hình app**: Ưu tiên chữ lớn, nút bấm và phân cấp giao diện (tự loại bỏ layer bị che bởi BottomSheet / lớp phủ tối).
  - **Screenshot (App Store / Google Play)**: Hỗ trợ chế độ **Xem cỡ thu nhỏ (Cỡ Store)** và tự động thích ứng chia vùng dọc (`Trên / Giữa / Dưới`) hoặc ngang (`Trái / Giữa / Phải`).
- **4 lớp phủ kết hợp linh hoạt**: Bản đồ nhiệt · Vùng tập trung (Focus Map) · Thứ tự nhìn (`1→5`) · Tỉ lệ nhìn từng vùng (`%` AOI).
- **So sánh A/B chống Bias**: So sánh 2 phương án song song với ngưỡng hòa `±7%` trong sai số mô hình; tự lưu kết quả vào layer Figma để xem lại ngay không cần chạy lại.
- **Tab Khả năng tiếp cận (Chạy tức thì không cần AI)**: Mô phỏng **Nheo mắt (Làm mờ)** và 3 dạng **Mù màu (Đỏ / Lục / Lam)**.

---

## Cài đặt & Sử dụng (Không cần build)

1. Clone hoặc tải repo này về máy:
   ```bash
   git clone https://github.com/hunkadunkaa/fovea-ui.git
   ```
2. Mở **Figma Desktop** → chọn menu **Plugins → Development → Import plugin from manifest...**
3. Chọn file [`plugin/manifest.json`](plugin/manifest.json).
4. Mở plugin từ **Plugins → Development → Local AI Heatmap** → lần đầu chọn **Tải model mặc định (~45 MB)** (tự lưu cache cho các lần sau) hoặc nạp file `.onnx` có sẵn trên máy.

---

## Cấu trúc thư mục

```text
figma-heatmap/
├── plugin/
│   ├── manifest.json                 # Cấu hình plugin Figma
│   ├── code.js                       # Sandbox Figma (preview, Z-order occlusion, Auto-Layout safe overlay)
│   └── ui.html                       # Giao diện v2 + ONNX Web Worker + Result Cards + 14 Popup (?)
├── scripts/
│   └── merge_dual_saliency_onnx.py   # Script Python gộp & tối ưu 2 model ONNX (chạy được trên Google Colab)
```

## Tự thay đổi nguồn tải Model
Toàn bộ cấu hình tải model nằm tập trung tại khối `MODEL_CONFIG` ở đầu thẻ `<script>` trong [`plugin/ui.html`](plugin/ui.html). Bạn có thể trỏ sang Hugging Face repo hoặc máy chủ nội bộ của riêng mình mà không cần build lại dự án.
