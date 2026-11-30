# Tài liệu và kết quả thực nghiệm — XAI-MPQ

Thư mục này lưu các báo cáo kết quả và snapshot số liệu/hình ảnh phục vụ đối chiếu trực tiếp với bài báo khoa học. Mã nguồn tái lập nằm trong [xai_mpq_baseline](../xai_mpq_baseline/README.md).

## Thứ tự đọc

1. **[Báo cáo PlantVillage (7 nhánh)](reports/BAO_CAO_KET_QUA.md):** đánh giá giải thích Grad-CAM dưới lượng tử hóa đồng nhất (`FP32`, `W8A8`, `W4A8`, `W2A8`), mốc tham chiếu 16-bit (`LAMP-Q native`), ablation `Accuracy-only` và phương pháp đề xuất **XAI-MPQ** tại ngân sách `0.65 × W8A8`.
   - Snapshot số liệu & heatmaps: [assets/plantvillage-v2/README.md](assets/plantvillage-v2/README.md)
2. **[Báo cáo PlantSeg (ảnh thực địa, 3 seeds)](reports/BAO_CAO_KET_QUA_Focused.md):** đánh giá định vị vùng bệnh (`RMA`, `Pointing Game`) và độ nhạy theo ngân sách (`0.65` → `0.35`) và profiling batch (`B4/8/16/32/64`) của **XAI-MPQ** so với `FP32` và `W8A8`.
   - Snapshot số liệu, overlays & biểu đồ: [assets/plantseg-focused-v1/README.md](assets/plantseg-focused-v1/README.md)

## Tóm tắt kết quả chính

| Dataset | Mốc / Phương pháp | Budget / Size | Accuracy | Macro-F1 | IoU15 (vs FP32) | RMA (PlantSeg) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| PlantVillage (seed 42) | `FP32` | 17.10 MB (3.79×) | 0.9982 | 0.9970 | 1.0000 | — |
| PlantVillage (seed 42) | `W8A8 (uniform)` | 4.52 MB (1.00×) | 0.9951 | 0.9950 | 0.6802 | — |
| PlantVillage (seed 42) | `LAMP-Q native (W4/8/16)` | 8.73 MB (1.93×) | 0.9946 | 0.9941 | 0.6805 | — |
| PlantVillage (seed 42) | `Accuracy-only` | 2.03 MB (0.45×) | 0.9643 | 0.9563 | 0.5226 | — |
| PlantVillage (seed 42) | **`XAI-MPQ (ours)`** | **2.93 MB (0.65×)** | **0.9951** | **0.9947** | **0.6762** | — |
| PlantSeg (3 seeds, B32) | `FP32` | 16.96 MB | 0.6739 ± 0.0237 | 0.6508 ± 0.0280 | 1.0000 | 0.3156 ± 0.0113 |
| PlantSeg (3 seeds, B32) | `W8A8 (uniform)` | 4.48 MB (1.00×) | 0.5308 ± 0.1538 | 0.4976 ± 0.1458 | 0.3585 ± 0.0895 | 0.2951 ± 0.0169 |
| PlantSeg (3 seeds, B32) | **`XAI-MPQ (0.65)`** | **2.91 MB (0.65×)** | **0.5254 ± 0.1336** | **0.4942 ± 0.1410** | **0.3544 ± 0.0957** | **0.2943 ± 0.0212** |

## Ghi chú tái lập

- Checkpoint `.pt`, dataset gốc và tensor `gallery.pt` không được commit vào Git; các mã băm SHA-256 và manifest chia dữ liệu được giữ đầy đủ trong `docs/assets/`.
- Toàn bộ bảng CSV/JSON trong `docs/assets/` giữ nguyên độ chính xác số thực; các bảng Markdown hiển thị 4 chữ số thập phân để dễ đọc.
