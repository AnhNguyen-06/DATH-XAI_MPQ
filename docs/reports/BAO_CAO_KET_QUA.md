# BÁO CÁO KẾT QUẢ: MobileNetV3 và XAI sau lượng tử hóa trên PlantVillage

> **Tài liệu chia sẻ trên GitHub.** Bảng số liệu và 7 hình trong báo cáo tham chiếu [snapshot công khai](../assets/plantvillage-v2/README.md). Checkpoint, dataset và full run được giữ ở local.

**Lần chạy:** `plantvillage_seed42_v2`.
**Phạm vi:** 7 nhánh trên PlantVillage 38 lớp, một training seed (`42`).

## Tóm tắt kết quả chính

- MobileNetV3-Large pretrained ImageNet được fine-tune trên PlantVillage (10 epochs), cố định checkpoint FP32 tốt nhất theo validation. Tất cả 7 nhánh xuất phát độc lập từ cùng checkpoint FP32 này.
- Ở mức đồng nhất 8-bit (`W8A8`), accuracy hầu như không đổi (**99.5128%** so với **99.8161%** của FP32), nhưng bản đồ Grad-CAM đã dịch chuyển đáng kể khỏi FP32 (`IoU15 = 0.6802`). Khi nén đồng loạt xuống 4-bit (`W4A8`) và 2-bit (`W2A8`), cả accuracy lẫn saliency map đều sụp đổ (`18.5604%` và `2.5924%`).
- Phương pháp đề xuất **XAI-MPQ (`xai_aware_budget0.65`)** đạt accuracy **99.5128%** (ngang bằng `W8A8`), `Macro-F1 = 0.9947`, `IoU15 = 0.6762` (chồng lấp CI95 với `W8A8`), với dung lượng ước tính **2.9333 MB** — tiết kiệm **35.0468%** bộ nhớ so với `W8A8` (**4.5160 MB**) và nén khoảng **5.8299×** so với trạng thái FP32.
- So với ablation **Accuracy-only (`accuracy_only_budget0.65`)** dưới cùng trần ngân sách (`96.4332%`, `IoU15 = 0.5226`, `2.0309 MB`), XAI-MPQ cao hơn **+3.08 điểm phần trăm accuracy** và **+0.1536 IoU15**.
- Mốc **LAMP-Q native (`W4/8/16`, `8.7307 MB`, gấp `1.93×` W8A8)** cho `IoU15 = 0.6805`, gần như không khác `W8A8`, cho thấy việc tăng bit trọng số lên 16-bit không khôi phục được drift phát sinh từ phần activation 8-bit dùng chung.
- **Định dạng trình bày:** Số thập phân trong bảng hiển thị 4 chữ số sau dấu chấm (ROUND_HALF_UP). CSV/JSON nguồn trong snapshot giữ nguyên độ chính xác đầy đủ.

## 1. Hướng triển khai và protocol đã chạy

```text
MobileNetV3-Large pretrained trên ImageNet
  → thay classifier cho 38 lớp và fine-tune trên PlantVillage, 10 epochs
  → chọn checkpoint có validation accuracy cao nhất
  → cố định checkpoint FP32 làm mốc trước nén
  → calibration và sensitivity profiling bằng dữ liệu train
  → tạo bit plan độc lập cho từng nhánh
  → đánh giá validation và khóa phương pháp/ngân sách
  → classification trên toàn bộ test (10.878 ảnh)
  → Grad-CAM và các metric similarity/faithfulness (512 ảnh test phân tầng)
  → Quantus robustness/sparseness trên tập con (32 ảnh)
  → bảng CSV/JSON, CI95 và heatmap đối chiếu FP32
```

### 1.1. Dữ liệu và checkpoint

| Thành phần | Số ảnh |
| --- | --- |
| train | 38896 |
| validation | 4323 |
| test | 10878 |
| calibration | 512 |
| profile_xai | 48 |
| test_xai | 512 |

Nguồn: `GVJahnavi/PlantVillage_dataset`. HF commit: `b145ef8c3e36ef8ed9e5fcc6ae53f2347e1074dc`.

Giữ nguyên test nguồn. Trước khi tách validation, loại 284 bản sao khỏi train nguồn: 89 bản sao nội bộ và 195 ảnh trùng test. Audit sau làm sạch xác nhận không còn ảnh RGB giống hệt giữa train/validation/test. Test nguồn còn 3 lượt bản sao nội bộ, được giữ nguyên và ghi nhận.

Calibration dùng 512 ảnh train (13–14 ảnh/lớp). Profiling XAI dùng 48 ảnh thuộc calibration. Test XAI dùng 512 ảnh cân bằng 13–14 ảnh/lớp.

Training hoàn tất 10 epochs, checkpoint best được chọn ở epoch 10 với validation accuracy `0.9963`. Test accuracy FP32 là `0.9982`. Không fine-tune/QAT sau lượng tử hóa.

Checkpoint SHA256: `775335e6076eb9d4770dba6fab830929057f953b99eae1bd93c17f5f65d11aee`.

### 1.2. Môi trường và batch size

| Hạng mục | Giá trị |
| --- | --- |
| Mô hình | mobilenetv3_large_100 |
| Seed | 42 |
| Input | 224 × 224, ImageNet normalization |
| GPU | Tesla T4 |
| PyTorch | 2.11.0+cu130 |
| torchvision | 0.26.0+cu130 |
| CUDA | 13.0000 |
| timm | 1.0.22 |
| Quantus | 0.6.0 |
| Train / calibration / profiling / classification batch | 32 / 32 / 32 / 32 |
| Grad-CAM / latency batch | 1 / 1 |

### 1.3. Phạm vi lượng tử hóa

- `Wb/A8`: trọng số Conv/Linear mô phỏng `b`-bit đối xứng theo output channel; activation đầu vào mỗi Conv/Linear mô phỏng affine 8-bit với min/max cố định từ calibration FP32. BN, bias, residual add, pooling và các phép phi tuyến giữ ở FP32.
- **Mô phỏng fake quantization:** Tensor vẫn ở dạng float sau quantize–dequantize; backward qua activation quantizer dùng identity STE. Kết quả chưa phải đo đạc kernel integer trên phần cứng biên thực tế.
- Profiling single-layer dùng reference `F' = W32/A8`; đánh giá drift cuối cùng so với `FP32 (W32/A32)`.
- `estimated_bytes` là tổng dung lượng packed weight ước tính cộng phần trạng thái FP32 cố định và metadata quantizer.

## 2. Bảy nhánh thực nghiệm

| ID | Tên đầy đủ trong output | Tiêu chí nén | Vai trò / phạm vi |
| --- | --- | --- | --- |
| N0 | `fp32` | Không nén | Mốc FP32 đã fine-tune |
| N1 | `uniform_w2a8` | Toàn bộ Conv/Linear 2-bit; A8 | Đối chứng nén đồng loạt cực thấp |
| N2 | `uniform_w4a8` | Toàn bộ Conv/Linear 4-bit; A8 | Đối chứng lượng tử hóa đồng loạt 4-bit |
| N3 | `uniform_w8a8` | Toàn bộ Conv/Linear 8-bit; A8 | Mốc lượng tử hóa 8-bit chuẩn |
| N4 | `lampq_native_w4_8_16a8` | Quy tắc ngưỡng SQNR (`C4`/`C16`); W4/8/16, A8 | Mốc tham chiếu mở rộng lên 16-bit trọng số (adaptation trên timm/quantizer chung) |
| N5 | `accuracy_only_budget0.65` | Accuracy drop single-layer + ILP W2/4/8, A8 | Ablation không thêm thành phần XAI |
| N6 | `xai_aware_budget0.65` | `0.5 × ΔAcc + 0.5 × ΔXAI` + ILP W2/4/8, A8 | Phương pháp đề xuất **XAI-MPQ** |

### 2.1. Accuracy-only và XAI-MPQ (XAI-aware)

- **Accuracy-only (`N5`)** dùng `max(0, ΔAcc)` chuẩn hóa min–max trên toàn bộ cặp `(layer, bit)`.
- **XAI-MPQ (`N6`)** kết hợp cùng thành phần accuracy đã chuẩn hóa với `ΔXAI = 1 − IoU15` (chuẩn hóa min–max riêng), trọng số cân bằng `α = 0.5, β = 0.5`. Map profiling không hợp lệ nhận penalty `drift = 1.0`.
- **LAMP-Q native (`N4`)** dùng quy tắc ngưỡng `C4/C16` với `gamma4 = 0.0100`, `gamma16 = -0.0050` trong không gian `{4, 8, 16}`-bit, ưu tiên `W16` khi cả hai ngưỡng thỏa mãn.

### 2.2. ILP và ngân sách

Bài toán 0-1 Multiple-Choice Knapsack ILP chọn đúng một mức bit trong `{2, 4, 8}` cho mỗi trong 64 layer Conv/Linear, tối thiểu hóa tổng surrogate cost với ràng buộc `estimated_bytes ≤ 2935384 bytes` (`0.65 × W8A8`). Nghiệm tối ưu bằng solver CBC là tối ưu toàn cục đối với hàm surrogate cộng dồn single-layer.

## 3. XAI metrics và cách đọc

| Nhóm | Metric | Ý nghĩa |
| --- | --- | --- |
| Giống FP32 | Cosine ↑ | Tương đồng toàn bản đồ saliency |
| Giống FP32 | Spearman ↑ | Tương quan thứ hạng attribution giữa các pixel |
| Giống FP32 | Top-15% IoU ↑ | Chồng lấp tập 15% pixel có attribution cao nhất (kèm IoU10/20 kiểm tra độ nhạy) |
| Faithfulness | Deletion AUC ↓ | Tốc độ giảm xác suất target khi xóa dần pixel quan trọng nhất |
| Faithfulness | Insertion AUC ↑ | Tốc độ phục hồi xác suất target khi thêm dần pixel quan trọng nhất |
| Quantus robustness | AvgSensitivity ↓ | Độ biến động của map dưới nhiễu đầu vào uniform `±0.0200` (10 lần, 32 ảnh) |
| Quantus concentration | Sparseness / Gini | Mức độ tập trung năng lượng attribution |
| Kiểm soát chất lượng | Invalid map / Degenerate perturbation | Phát hiện map hằng/zero và suy biến sau nhiễu |

- Grad-CAM trích xuất tại `blocks.6` (`1 × 960 × 7 × 7`), nội suy lên `224 × 224` và chuẩn hóa min–max theo ảnh.
- Đánh giá drift dùng chung target = lớp dự đoán của FP32. Deletion/Insertion chạy trên chính mô hình đang đánh giá với 20 bước và baseline là ImageNet mean RGB.
- Map gốc hằng/zero bị loại khỏi metric cần thứ hạng (không thay bằng 0); `N1` có 53/512 map gốc không hợp lệ.

## 4. Bảng kết quả — hiển thị 4 chữ số thập phân

Nguồn: [results.csv](../assets/plantvillage-v2/results.csv) và [results.json](../assets/plantvillage-v2/results.json).

### 4.1. Classification và dung lượng

| Nhánh | Accuracy | Macro-F1 | Test n | XAI n | Estimated bytes |
| --- | --- | --- | --- | --- | --- |
| N0 (`fp32`) | 0.9982 | 0.9970 | 10878 | 512 | 17100808 |
| N1 (`uniform_w2a8`) | 0.0260 | 0.0078 | 10878 | 512 | 1351042 |
| N2 (`uniform_w4a8`) | 0.1856 | 0.1766 | 10878 | 512 | 2406020 |
| N3 (`uniform_w8a8`) | 0.9951 | 0.9950 | 10878 | 512 | 4515976 |
| N4 (`lampq_native_w4_8_16a8`) | 0.9946 | 0.9941 | 10878 | 512 | 8730704 |
| N5 (`accuracy_only_budget0.65`) | 0.9643 | 0.9563 | 10878 | 512 | 2030900 |
| N6 (`xai_aware_budget0.65`) | 0.9951 | 0.9947 | 10878 | 512 | 2933272 |

### 4.2. Saliency similarity so với FP32

| Nhánh | Cosine ↑ | Spearman ↑ | IoU15 ↑ | IoU10 ↑ | IoU20 ↑ |
| --- | --- | --- | --- | --- | --- |
| N0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| N1 | 0.5311 | -0.0168 | 0.0783 | 0.0527 | 0.1054 |
| N2 | 0.7718 | 0.4536 | 0.3133 | 0.2888 | 0.3395 |
| N3 | 0.9795 | 0.9081 | 0.6802 | 0.6618 | 0.6994 |
| N4 | 0.9794 | 0.9088 | 0.6805 | 0.6600 | 0.6995 |
| N5 | 0.9452 | 0.7897 | 0.5226 | 0.4888 | 0.5510 |
| N6 | 0.9789 | 0.9054 | 0.6762 | 0.6589 | 0.6959 |

### 4.3. Faithfulness

| Nhánh | Deletion AUC ↓ | Insertion AUC ↑ |
| --- | --- | --- |
| N0 | 0.1946 | 0.3138 |
| N1 | 0.0222 | 0.0289 |
| N2 | 0.0457 | 0.1180 |
| N3 | 0.3127 | 0.7277 |
| N4 | 0.3134 | 0.7232 |
| N5 | 0.2664 | 0.6577 |
| N6 | 0.3141 | 0.7303 |

### 4.4. Metric từ Quantus

| Nhánh | Gini | AvgSensitivity ↓ | Degenerate perturbation rate |
| --- | --- | --- | --- |
| N0 | 0.3677 | 0.0183 | 0.0000 |
| N1 | 0.5287 | 0.2228 | 0.0000 |
| N2 | 0.5344 | 0.1923 | 0.0000 |
| N3 | 0.3923 | 0.1262 | 0.0000 |
| N4 | 0.3925 | 0.1248 | 0.0000 |
| N5 | 0.3987 | 0.1467 | 0.0000 |
| N6 | 0.3958 | 0.1263 | 0.0000 |

### 4.5. Số mẫu hợp lệ và map failure

| Nhánh | Original map invalid rate | Drift n hợp lệ | Cùng đúng: IoU n hợp lệ | Quantus: ảnh gốc hợp lệ | AvgSensitivity n hợp lệ |
| --- | --- | --- | --- | --- | --- |
| N0 | 0.0000 | 512 | 509 | 32 | 32 |
| N1 | 0.1035 | 459 | 12 | 28 | 28 |
| N2 | 0.0000 | 512 | 110 | 32 | 32 |
| N3 | 0.0000 | 512 | 508 | 32 | 32 |
| N4 | 0.0000 | 512 | 507 | 32 | 32 |
| N5 | 0.0000 | 512 | 485 | 32 | 32 |
| N6 | 0.0000 | 512 | 508 | 32 | 32 |

### 4.6. Similarity trên nhóm cả FP32 và nhánh nén cùng dự đoán đúng

| Nhánh | Cosine ↑ | Spearman ↑ | IoU15 ↑ | IoU10 ↑ | IoU20 ↑ |
| --- | --- | --- | --- | --- | --- |
| N0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| N1 | 0.7387 | 0.0354 | 0.0534 | 0.0308 | 0.0889 |
| N2 | 0.8853 | 0.5777 | 0.3889 | 0.3710 | 0.4131 |
| N3 | 0.9794 | 0.9080 | 0.6800 | 0.6616 | 0.6992 |
| N4 | 0.9794 | 0.9088 | 0.6806 | 0.6600 | 0.6996 |
| N5 | 0.9476 | 0.7947 | 0.5280 | 0.4934 | 0.5572 |
| N6 | 0.9789 | 0.9052 | 0.6761 | 0.6588 | 0.6958 |

### 4.7. Faithfulness trên nhóm cùng dự đoán đúng

| Nhánh | Deletion AUC ↓ | Insertion AUC ↑ |
| --- | --- | --- |
| N0 | 0.1954 | 0.3148 |
| N1 | 0.1845 | 0.2189 |
| N2 | 0.1929 | 0.4574 |
| N3 | 0.3144 | 0.7300 |
| N4 | 0.3159 | 0.7260 |
| N5 | 0.2777 | 0.6779 |
| N6 | 0.3158 | 0.7324 |

### 4.8. CI95 đã lưu cho các metric trọng tâm

| Nhánh | IoU15 CI95 | IoU15 n | AvgSensitivity CI95 | Sensitivity n |
| --- | --- | --- | --- | --- |
| N0 | [1.0000, 1.0000] | 512 | [0.0166, 0.0206] | 32 |
| N1 | [0.0698, 0.0871] | 459 | [0.1775, 0.2703] | 28 |
| N2 | [0.2983, 0.3301] | 512 | [0.1707, 0.2150] | 32 |
| N3 | [0.6677, 0.6933] | 512 | [0.1162, 0.1378] | 32 |
| N4 | [0.6678, 0.6934] | 512 | [0.1139, 0.1370] | 32 |
| N5 | [0.5080, 0.5378] | 512 | [0.1321, 0.1634] | 32 |
| N6 | [0.6635, 0.6889] | 512 | [0.1149, 0.1396] | 32 |

## 5. Bit plan thực tế

| Nhánh | Layer W2 | Layer W4 | Layer W8 | Layer W16 | Số weight ở W2 |
| --- | --- | --- | --- | --- | --- |
| N0 | — | — | — | — | — |
| N1 | 64 | 0 | 0 | 0 | 4219912 |
| N2 | 0 | 64 | 0 | 0 | 0 |
| N3 | 0 | 0 | 64 | 0 | 0 |
| N4 | 0 | 2 | 0 | 62 | 0 |
| N5 | 15 | 25 | 24 | 0 | 1924352 |
| N6 | 1 | 14 | 49 | 0 | 1728 |

Tổng cộng có 64 layer Conv/Linear với 4.219.912 trọng số được phân bổ bit:

- **XAI-MPQ (`N6`)** giữ 49 layer ở W8 và đưa 14 layer lớn (chiếm khoảng `74.9498%` tổng trọng số) về W4, chỉ đặt đúng 1 layer (`blocks.2.0.se.conv_expand`, 1.728 trọng số) ở W2.
- **LAMP-Q native (`N4`)** chọn 62 layer W16 và 2 layer W4 (`99.9181%` trọng số ở W16), sử dụng bộ nhớ gần gấp đôi W8A8 (`8.7307 MB`).
- **Accuracy-only (`N5`)** có nhiều layer nhận cost accuracy drop bằng 0 sau clamp trên 512 ảnh calibration, nên solver dừng ở nghiệm dùng ít bộ nhớ hơn (`2.0309 MB`, `45%` W8A8) và giảm rõ rệt cả accuracy (`96.43%`) lẫn `IoU15` (`0.5226`). Thành phần `ΔXAI` trong XAI-MPQ phá vỡ các vị trí hòa này để phân bổ ngân sách vào các layer nhạy cảm với bản đồ giải thích.

## 6. Saliency map từng nhánh đối chiếu FP32

Ba cột lần lượt là **Input / FP32 Grad-CAM / Candidate Grad-CAM** trên cùng 8 ảnh đầu cố định của tập test XAI (cùng target FP32):

| Dòng hình | Sample ID | Nhãn thật | Target FP32 |
| --- | --- | --- | --- |
| 1 | test:4487 | `Peach___healthy` | `Peach___healthy` |
| 2 | test:7905 | `Tomato___Late_blight` | `Tomato___Late_blight` |
| 3 | test:341 | `Apple___healthy` | `Apple___healthy` |
| 4 | test:1392 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` |
| 5 | test:3912 | `Orange___Haunglongbing_(Citrus_greening)` | `Orange___Haunglongbing_(Citrus_greening)` |
| 6 | test:4559 | `Pepper,_bell___Bacterial_spot` | `Pepper,_bell___Bacterial_spot` |
| 7 | test:7786 | `Tomato___Early_blight` | `Tomato___Early_blight` |
| 8 | test:562 | `Apple___healthy` | `Apple___healthy` |

### 6.1. N0 — FP32

![N0 Input, FP32 và candidate Grad-CAM](../assets/plantvillage-v2/evaluation/fp32/heatmaps.png)

Dữ liệu từng ảnh: [evaluation/fp32/per_image.csv](../assets/plantvillage-v2/evaluation/fp32/per_image.csv).

### 6.2. N1 — Uniform W2/A8

Pattern sụp đổ mạnh; dòng 2 thành map zero; cả 8 ví dụ dự đoán sai (53/512 map không hợp lệ toàn tập).

![N1 Input, FP32 và candidate Grad-CAM](../assets/plantvillage-v2/evaluation/uniform_w2a8/heatmaps.png)

Dữ liệu từng ảnh: [evaluation/uniform_w2a8/per_image.csv](../assets/plantvillage-v2/evaluation/uniform_w2a8/per_image.csv).

### 6.3. N2 — Uniform W4/A8

Vị trí và hình thái vùng nóng lệch mạnh so với FP32; accuracy giảm xuống 18.56%.

![N2 Input, FP32 và candidate Grad-CAM](../assets/plantvillage-v2/evaluation/uniform_w4a8/heatmaps.png)

Dữ liệu từng ảnh: [evaluation/uniform_w4a8/per_image.csv](../assets/plantvillage-v2/evaluation/uniform_w4a8/per_image.csv).

### 6.4. N3 — Uniform W8/A8

Giữ phần lớn cấu trúc FP32 và dự đoán đúng cả 8 ảnh, nhưng `IoU15` toàn tập đạt `0.6802`.

![N3 Input, FP32 và candidate Grad-CAM](../assets/plantvillage-v2/evaluation/uniform_w8a8/heatmaps.png)

Dữ liệu từng ảnh: [evaluation/uniform_w8a8/per_image.csv](../assets/plantvillage-v2/evaluation/uniform_w8a8/per_image.csv).

### 6.5. N4 — LAMP-Q native (W4/8/16, A8)

Chất lượng tương đương `W8A8` (`IoU15 = 0.6805`) nhưng gần toàn bộ trọng số giữ ở W16 (`8.7307 MB`).

![N4 Input, FP32 và candidate Grad-CAM](../assets/plantvillage-v2/evaluation/lampq_native_w4_8_16a8/heatmaps.png)

Dữ liệu từng ảnh: [evaluation/lampq_native_w4_8_16a8/per_image.csv](../assets/plantvillage-v2/evaluation/lampq_native_w4_8_16a8/per_image.csv).

### 6.6. N5 — Accuracy-only MPQ

Vùng nóng dịch chuyển và co/giãn rõ hơn so với `W8A8` và `XAI-MPQ`; dòng 6 dự đoán sai.

![N5 Input, FP32 và candidate Grad-CAM](../assets/plantvillage-v2/evaluation/accuracy_only_budget0.65/heatmaps.png)

Dữ liệu từng ảnh: [evaluation/accuracy_only_budget0.65/per_image.csv](../assets/plantvillage-v2/evaluation/accuracy_only_budget0.65/per_image.csv).

### 6.7. N6 — XAI-MPQ (XAI-aware)

Giữ sát cấu trúc bản đồ Grad-CAM của `W8A8` và đúng cả 8 ví dụ với mức tiết kiệm 35% dung lượng so với `W8A8`.

![N6 Input, FP32 và candidate Grad-CAM](../assets/plantvillage-v2/evaluation/xai_aware_budget0.65/heatmaps.png)

Dữ liệu từng ảnh: [evaluation/xai_aware_budget0.65/per_image.csv](../assets/plantvillage-v2/evaluation/xai_aware_budget0.65/per_image.csv).

## 7. Nhận xét kỹ thuật và giới hạn

- **Drift xảy ra trước khi accuracy giảm:** `W8A8` giữ accuracy 99.51% nhưng `IoU15` đã giảm còn `0.6802` và `AvgSensitivity` tăng từ `0.0183` lên `0.1262`. Việc nâng trọng số lên 16-bit (`N4`) cũng không đưa `IoU15` về `1.0`, gợi ý phần lớn drift ở 8-bit đến từ lượng tử hóa activation A8.
- **Đóng góp của thành phần XAI:** Dưới cùng trần `0.65 × W8A8`, `XAI-MPQ` đạt `99.51%` accuracy và `0.6762` IoU15 (tiệm cận `W8A8`), vượt rõ `Accuracy-only` (`96.43%`, `0.5226`). Do `Accuracy-only` chỉ sử dụng `0.45 × W8A8`, cần thêm thí nghiệm ablation với accuracy-only sử dụng cùng dung lượng thực tế trong hướng mở rộng.
- **Phạm vi bằng chứng:** PlantVillage chạy 1 training seed (`42`), nền phòng thí nghiệm và chưa có mask vùng bệnh ground truth (phần đánh giá định vị trên ảnh thực địa có mask được thực hiện trên PlantSeg trong [BAO_CAO_KET_QUA_Focused.md](BAO_CAO_KET_QUA_Focused.md)).

## 8. Nguồn và provenance

- [results.csv](../assets/plantvillage-v2/results.csv), [results.json](../assets/plantvillage-v2/results.json)
- [config.json](../assets/plantvillage-v2/config.json), [environment.json](../assets/plantvillage-v2/environment.json)
- [training_history.csv](../assets/plantvillage-v2/training_history.csv), [training_complete.json](../assets/plantvillage-v2/training_complete.json)
- [data_manifest.json](../assets/plantvillage-v2/data_manifest.json), [deduplication_report.json](../assets/plantvillage-v2/deduplication_report.json), [duplicate_audit.json](../assets/plantvillage-v2/duplicate_audit.json)
- [model_inventory.json](../assets/plantvillage-v2/model_inventory.json), [profile_b32.json](../assets/plantvillage-v2/profile_b32.json), [bit_plans.json](../assets/plantvillage-v2/bit_plans.json)
- [validation_results.csv](../assets/plantvillage-v2/validation_results.csv), [frozen_evaluation.json](../assets/plantvillage-v2/frozen_evaluation.json)

## Phụ lục A. Thời gian evaluation được ghi trong output

| Nhánh | seconds | quantus_refresh_seconds |
| --- | --- | --- |
| N0 (`fp32`) | 187.6009 | 14.0828 |
| N1 (`uniform_w2a8`) | 266.5825 | 15.6585 |
| N2 (`uniform_w4a8`) | 295.4615 | 18.4425 |
| N3 (`uniform_w8a8`) | 298.2204 | 18.2159 |
| N4 (`lampq_native_w4_8_16a8`) | 290.4951 | 18.5724 |
| N5 (`accuracy_only_budget0.65`) | 291.2957 |  |
| N6 (`xai_aware_budget0.65`) | 290.6211 |  |

## Phụ lục B. Bảng CSV hiển thị 4 chữ số thập phân

```csv
method,classification_accuracy,macro_f1,test_n,xai_n,invalid_candidate_map_rate,invalid_reference_map_rate,estimated_bytes,seconds,cosine,cosine_both_correct,spearman,spearman_both_correct,iou15,iou15_both_correct,iou10,iou10_both_correct,iou20,iou20_both_correct,deletion_auc,deletion_auc_both_correct,insertion_auc,insertion_auc_both_correct,quantus_gini,quantus_avg_sensitivity,quantus_degenerate_perturbation_rate,quantus_protocol,quantus_refresh_seconds
fp32,0.9982,0.9970,10878,512,0.0000,0.0000,17100808,187.6009,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,0.1946,0.1954,0.3138,0.3148,0.3677,0.0183,0.0000,per_image_seeded_degenerate_guard_v2,14.0828
uniform_w2a8,0.0260,0.0078,10878,512,0.1035,0.0000,1351042,266.5825,0.5311,0.7387,-0.0168,0.0354,0.0783,0.0534,0.0527,0.0308,0.1054,0.0889,0.0222,0.1845,0.0289,0.2189,0.5287,0.2228,0.0000,per_image_seeded_degenerate_guard_v2,15.6585
uniform_w4a8,0.1856,0.1766,10878,512,0.0000,0.0000,2406020,295.4615,0.7718,0.8853,0.4536,0.5777,0.3133,0.3889,0.2888,0.3710,0.3395,0.4131,0.0457,0.1929,0.1180,0.4574,0.5344,0.1923,0.0000,per_image_seeded_degenerate_guard_v2,18.4425
uniform_w8a8,0.9951,0.9950,10878,512,0.0000,0.0000,4515976,298.2204,0.9795,0.9794,0.9081,0.9080,0.6802,0.6800,0.6618,0.6616,0.6994,0.6992,0.3127,0.3144,0.7277,0.7300,0.3923,0.1262,0.0000,per_image_seeded_degenerate_guard_v2,18.2159
lampq_native_w4_8_16a8,0.9946,0.9941,10878,512,0.0000,0.0000,8730704,290.4951,0.9794,0.9794,0.9088,0.9088,0.6805,0.6806,0.6600,0.6600,0.6995,0.6996,0.3134,0.3159,0.7232,0.7260,0.3925,0.1248,0.0000,per_image_seeded_degenerate_guard_v2,18.5724
accuracy_only_budget0.65,0.9643,0.9563,10878,512,0.0000,0.0000,2030900,291.2957,0.9452,0.9476,0.7897,0.7947,0.5226,0.5280,0.4888,0.4934,0.5510,0.5572,0.2664,0.2777,0.6577,0.6779,0.3987,0.1467,0.0000,per_image_seeded_degenerate_guard_v2,
xai_aware_budget0.65,0.9951,0.9947,10878,512,0.0000,0.0000,2933272,290.6211,0.9789,0.9789,0.9054,0.9052,0.6762,0.6761,0.6589,0.6588,0.6959,0.6958,0.3141,0.3158,0.7303,0.7324,0.3958,0.1263,0.0000,per_image_seeded_degenerate_guard_v2,
```
