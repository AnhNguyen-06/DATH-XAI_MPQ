# BÁO CÁO KẾT QUẢ PlantSeg Focused (In-the-Wild)

**Lần chạy:** `plantseg_focused_v1`.

Báo cáo đánh giá **MobileNetV3-Large** và **XAI-MPQ (XAI-aware)** trên tập con 10 lớp **PlantSeg** (3 bệnh ngô và 7 bệnh cà chua thực địa có mask vết bệnh), qua ba training seeds (`42`, `43`, `44`), năm profiling batches (`B4`, `B8`, `B16`, `B32`, `B64`) và năm trần dung lượng (`0.65`, `0.50`, `0.45`, `0.40`, `0.35` × W8A8). Các bảng và hình dẫn tới snapshot trong [docs/assets/plantseg-focused-v1/](../assets/plantseg-focused-v1/README.md).

## Tóm tắt kết quả chính

- Lưới thí nghiệm hoàn tất **105 dòng** (`3 seeds × 5 batches × 7 cấu hình`: `FP32`, `W8A8`, và 5 mức ngân sách `XAI-MPQ`), với **75 nghiệm ILP** đạt trạng thái `optimal` và cả ba checkpoint FP32 hoàn tất 10 epochs.
- Bảng chính dùng profiling `B32` và trung bình đều 3 training seeds `42, 43, 44` (`mean ± sample SD`). Toàn bộ 5 batch (`B4/8/16/32/64`) và từng seed riêng được báo cáo đầy đủ trong các bảng bổ sung và Phụ lục B.
- Tại trần **`0.65 × W8A8` (`2.91 MB`)**, **XAI-MPQ** giữ mức định vị vùng bệnh tương đương `W8A8` (`4.48 MB`): `RMA = 0.2943 ± 0.0212` so với `0.2951 ± 0.0169`, `Pointing Game = 0.3854 ± 0.0226` so với `0.3724 ± 0.0458`, và `Accuracy = 0.5254 ± 0.1336` so với `0.5308 ± 0.1538`, tiết kiệm **35%** dung lượng bộ nhớ so với `W8A8`.
- Cả `W8A8` và `XAI-MPQ 0.65` đều thấp hơn mốc `FP32` (`RMA = 0.3156 ± 0.0113`, `Pointing Game = 0.4479 ± 0.0325`, `Accuracy = 0.6739 ± 0.0237`), cho thấy lượng tử hóa đã làm giảm mức tập trung vào vùng bệnh ngay từ mức 8-bit.
- Khi siết chặt ngân sách từ `0.65` xuống `0.35`, `Accuracy` giảm từ `0.5254` xuống `0.1214`, `IoU15` giảm từ `0.3544` xuống `0.1133`, `RMA` giảm từ `0.2943` xuống `0.2221` (tiệm cận tỷ lệ diện tích ROI trung bình `0.2097`), và `Pointing Game` giảm từ `0.3854` xuống `0.1958`.
- Độ lệch chuẩn giữa các seed ở `W8A8` và `XAI-MPQ 0.65` chủ yếu đến từ seed 43 (`W8A8` đạt `0.3533` so với `0.6196` ở seed 42 và 44).

## 1. Hướng triển khai và protocol đã chạy

```text
MobileNetV3-Large pretrained ImageNet
  → fine-tune riêng trên PlantSeg với seed 42, 43, 44
  → chọn checkpoint FP32 tốt nhất bằng validation
  → cố định 512 ảnh calibration và 128 ảnh profiling XAI từ train
  → đo sensitivity từng layer với W2/W4/W8, activation A8
  → khảo sát profiling batch 32, 4, 8, 16, 64; Grad-CAM luôn B1
  → XAI-MPQ tại trần 0.65 / 0.50 / 0.45 / 0.40 / 0.35 × W8A8
  → đánh giá và khóa cấu hình trên validation trước test
  → classification trên 184 ảnh test
  → XAI trên 128 ảnh test, Quantus và random control trên tối đa 16 ảnh
  → đối chiếu Grad-CAM với FP32 và mask vùng bệnh ground truth của PlantSeg
```

### 1.1. Dữ liệu và checkpoint

Nguồn dữ liệu: **PlantSeg v7** (Zenodo record `17719108`, MD5 `9358a66dff88cdd15c4fe009763c40a3`). Mười lớp bệnh (3 bệnh ngô, 7 bệnh cà chua) được chốt trước khi xem test. [PlantSeg](https://github.com/tqwei05/PlantSeg), [Zenodo v7](https://zenodo.org/records/17719108).

| Lớp | Train | Validation | Test |
| --- | --- | --- | --- |
| corn gray leaf spot | 49 | 10 | 17 |
| corn northern leaf blight | 65 | 9 | 18 |
| corn rust | 84 | 13 | 23 |
| tomato bacterial leaf spot | 62 | 8 | 16 |
| tomato early blight | 102 | 16 | 33 |
| tomato late blight | 84 | 14 | 19 |
| tomato leaf mold | 71 | 13 | 18 |
| tomato mosaic virus | 27 | 4 | 8 |
| tomato septoria leaf spot | 62 | 13 | 18 |
| tomato yellow leaf curl virus | 41 | 4 | 14 |
| Tổng | 647 | 104 | 184 |

Calibration dùng 512 ảnh train, profiling XAI dùng 128 ảnh thuộc calibration, test XAI dùng 128 ảnh cố định từ 184 ảnh test (sampling seed `42`). Audit đã loại 20 dòng có nhãn mâu thuẫn trước huấn luyện.

| Seed | Best epoch | Train acc ở best epoch | Best validation acc | FP32 test acc | W8A8 test acc |
| --- | --- | --- | --- | --- | --- |
| 42 | 8 | 0.9907 | 0.6923 | 0.6576 | 0.6196 |
| 43 | 6 | 0.9830 | 0.7308 | 0.7011 | 0.3533 |
| 44 | 6 | 0.9784 | 0.6923 | 0.6630 | 0.6196 |

### 1.2. Môi trường và batch size

| Hạng mục | Giá trị |
| --- | --- |
| Mô hình | mobilenetv3_large_100 |
| Input | 224 × 224, ImageNet normalization |
| Training seeds | 42, 43, 44 |
| Sampling seed | 42 |
| GPU | Tesla T4 |
| CUDA / PyTorch / Quantus / PuLP | 13.0 / 2.14.1+cu130 / 0.6.0 / 3.3.0 |
| Train / calibration / classification batch | 32 / 32 / 32 |
| Profiling logits batch | 32, 4, 8, 16, 64 |
| Grad-CAM batch | 1 |

### 1.3. Phạm vi lượng tử hóa và ngân sách ILP

- Trọng số Conv/Linear mô phỏng `W2/W4/W8` symmetric per-output-channel; input activation mô phỏng affine `A8` với range cố định từ calibration FP32. BN, bias, residual add và phi tuyến chạy FP32; backward qua activation dùng identity STE.
- `W8A8` của kiến trúc 10 lớp có `estimated_bytes = 4.479.912` (`4.4799 MB`), `FP32 = 16.957.336` (`16.9573 MB`), gồm 64 layer Conv/Linear (`4.184.072` trọng số) và `295.840` fixed bytes.

| Trần / W8A8 | Trần byte | Trần MB |
| --- | --- | --- |
| 0.65 | 2911942 | 2.9119 |
| 0.50 | 2239956 | 2.2400 |
| 0.45 | 2015960 | 2.0160 |
| 0.40 | 1791964 | 1.7920 |
| 0.35 | 1567969 | 1.5680 |

## 2. Các cấu hình thực nghiệm

| Nhánh | Tên trong artifact | Tiêu chí | Vai trò |
| --- | --- | --- | --- |
| FP32 | `fp32` | Checkpoint đã fine-tune từng seed | Mốc trước nén |
| W8A8 | `uniform_w8a8` | Toàn bộ Conv/Linear W8, A8 | Mốc lượng tử hóa 8-bit |
| XAI-MPQ | `xai_aware_budget*` | `0.5 × normalized ΔAcc + 0.5 × normalized(1 − IoU15)` + ILP (`W2/4/8`) | Phương pháp đề xuất ở 5 trần ngân sách |

## 3. XAI metrics và cách đọc

- **Similarity với FP32:** `Cosine`, `Spearman`, `IoU15` (kèm `IoU10/20`) trên 128 ảnh test XAI với target = lớp dự đoán của FP32.
- **Faithfulness:** `Deletion AUC ↓`, `Insertion AUC ↑` (20 bước, baseline ImageNet mean RGB) kèm random-order control trên 16 ảnh đầu.
- **Quantus:** `Gini` và `AvgSensitivity ↓` trên 16 ảnh đầu (10 lần nhiễu uniform `±0.0200`).
- **Localization (PlantSeg):** `Relevance Mass Accuracy (RMA) ↑`, `Pointing Game ↑`, và `Mass − ROI area` đánh giá trên 128 ảnh test XAI với target = lớp bệnh ground truth (tỷ lệ diện tích vùng bệnh trung bình `0.2097`).

## 4. Bảng kết quả — hiển thị 4 chữ số thập phân (B32, mean ± sample SD trên 3 seeds)

Nguồn: [study_results.csv](../assets/plantseg-focused-v1/study_results.csv), [summary_b32_across_seeds.csv](../assets/plantseg-focused-v1/analysis/summary_b32_across_seeds.csv).

### 4.1. Classification và dung lượng

| Cấu hình | Accuracy | Macro-F1 | MB trung bình | Giảm acc so FP32 (pp) |
| --- | --- | --- | --- | --- |
| FP32 | 0.6739 ± 0.0237 | 0.6508 ± 0.0280 | 16.9573 | 0.0000 |
| W8A8 | 0.5308 ± 0.1538 | 0.4976 ± 0.1458 | 4.4799 | 14.3116 |
| XAI-MPQ 0.65 | 0.5254 ± 0.1336 | 0.4942 ± 0.1410 | 2.9093 | 14.8551 |
| XAI-MPQ 0.50 | 0.2699 ± 0.0443 | 0.2294 ± 0.0172 | 2.2391 | 40.3986 |
| XAI-MPQ 0.45 | 0.2536 ± 0.0157 | 0.2165 ± 0.0243 | 2.0157 | 42.0290 |
| XAI-MPQ 0.40 | 0.2518 ± 0.0191 | 0.2012 ± 0.0385 | 1.7912 | 42.2101 |
| XAI-MPQ 0.35 | 0.1214 ± 0.0314 | 0.0992 ± 0.0228 | 1.5676 | 55.2536 |

### 4.2. Saliency similarity so với FP32

| Cấu hình | Cosine ↑ | Spearman ↑ | IoU15 ↑ | IoU10 ↑ | IoU20 ↑ |
| --- | --- | --- | --- | --- | --- |
| FP32 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| W8A8 | 0.7818 ± 0.0826 | 0.5461 ± 0.1313 | 0.3585 ± 0.0895 | 0.3216 ± 0.0904 | 0.3870 ± 0.0847 |
| XAI-MPQ 0.65 | 0.7732 ± 0.0907 | 0.5184 ± 0.1474 | 0.3544 ± 0.0957 | 0.3206 ± 0.0940 | 0.3817 ± 0.0944 |
| XAI-MPQ 0.50 | 0.6038 ± 0.0326 | 0.2530 ± 0.0490 | 0.1936 ± 0.0203 | 0.1596 ± 0.0185 | 0.2240 ± 0.0206 |
| XAI-MPQ 0.45 | 0.5642 ± 0.0202 | 0.2138 ± 0.0373 | 0.1769 ± 0.0133 | 0.1444 ± 0.0109 | 0.2086 ± 0.0140 |
| XAI-MPQ 0.40 | 0.5440 ± 0.0327 | 0.1862 ± 0.0435 | 0.1614 ± 0.0167 | 0.1297 ± 0.0147 | 0.1930 ± 0.0194 |
| XAI-MPQ 0.35 | 0.4781 ± 0.0132 | 0.0896 ± 0.0403 | 0.1133 ± 0.0103 | 0.0832 ± 0.0100 | 0.1443 ± 0.0101 |

### 4.3. Faithfulness và Random-Order Control

| Cấu hình | Deletion AUC ↓ | Insertion AUC ↑ | Mean p(target) ảnh gốc | Random del − CAM del | CAM ins − random ins |
| --- | --- | --- | --- | --- | --- |
| FP32 | 0.1562 ± 0.0163 | 0.2161 ± 0.0245 | 0.8333 | 0.0934 | -0.0086 |
| W8A8 | 0.1446 ± 0.0048 | 0.2130 ± 0.0366 | 0.5444 | 0.0339 | 0.0633 |
| XAI-MPQ 0.65 | 0.1406 ± 0.0038 | 0.2033 ± 0.0323 | 0.5369 | 0.0383 | 0.0587 |
| XAI-MPQ 0.50 | 0.1154 ± 0.0054 | 0.1362 ± 0.0033 | 0.2492 | 0.0024 | 0.0345 |
| XAI-MPQ 0.45 | 0.1164 ± 0.0094 | 0.1358 ± 0.0058 | 0.2215 | 0.0216 | 0.0021 |
| XAI-MPQ 0.40 | 0.1242 ± 0.0152 | 0.1338 ± 0.0118 | 0.2172 | -0.0033 | -0.0083 |
| XAI-MPQ 0.35 | 0.1046 ± 0.0277 | 0.1165 ± 0.0171 | 0.1187 | -0.0119 | 0.0174 |

### 4.4. Metric từ Quantus và số mẫu hợp lệ

| Cấu hình | Gini | AvgSensitivity ↓ | Degenerate noise rate | Drift map invalid (42/43/44) | Both-correct n (42/43/44) |
| --- | --- | --- | --- | --- | --- |
| FP32 | 0.5649 ± 0.0170 | 0.0638 ± 0.0077 | 0.0000 ± 0.0000 | 0/0/0 | 81/84/84 |
| W8A8 | 0.5625 ± 0.0239 | 0.4894 ± 0.0928 | 0.0000 ± 0.0000 | 0/0/0 | 65/41/62 |
| XAI-MPQ 0.65 | 0.5777 ± 0.0297 | 0.5248 ± 0.1140 | 0.0000 ± 0.0000 | 0/0/0 | 68/39/58 |
| XAI-MPQ 0.50 | 0.5984 ± 0.0279 | 0.6238 ± 0.0354 | 0.0000 ± 0.0000 | 0/0/0 | 23/21/30 |
| XAI-MPQ 0.45 | 0.6038 ± 0.0494 | 0.7216 ± 0.0605 | 0.0000 ± 0.0000 | 0/0/0 | 21/19/29 |
| XAI-MPQ 0.40 | 0.6197 ± 0.0368 | 0.7630 ± 0.0591 | 0.0000 ± 0.0000 | 0/0/0 | 22/22/27 |
| XAI-MPQ 0.35 | 0.5835 ± 0.0384 | 0.7762 ± 0.1028 | 0.0000 ± 0.0000 | 0/1/0 | 17/7/9 |

### 4.5. Localization so với mask bệnh PlantSeg

Target là lớp ground truth; mean tỷ lệ diện tích ROI là `0.2097`.

| Cấu hình | RMA ↑ | Pointing Game ↑ | Mass − area | RMA trên nhóm model đúng |
| --- | --- | --- | --- | --- |
| FP32 | 0.3156 ± 0.0113 | 0.4479 ± 0.0325 | 0.1059 ± 0.0113 | 0.3183 ± 0.0122 |
| W8A8 | 0.2951 ± 0.0169 | 0.3724 ± 0.0458 | 0.0854 ± 0.0169 | 0.3206 ± 0.0014 |
| XAI-MPQ 0.65 | 0.2943 ± 0.0212 | 0.3854 ± 0.0226 | 0.0846 ± 0.0212 | 0.3331 ± 0.0138 |
| XAI-MPQ 0.50 | 0.2509 ± 0.0099 | 0.2995 ± 0.0325 | 0.0412 ± 0.0099 | 0.2658 ± 0.0248 |
| XAI-MPQ 0.45 | 0.2406 ± 0.0183 | 0.2266 ± 0.0547 | 0.0309 ± 0.0183 | 0.2599 ± 0.0532 |
| XAI-MPQ 0.40 | 0.2492 ± 0.0315 | 0.2682 ± 0.1020 | 0.0395 ± 0.0315 | 0.2420 ± 0.0291 |
| XAI-MPQ 0.35 | 0.2221 ± 0.0121 | 0.1958 ± 0.0086 | 0.0123 ± 0.0121 | 0.2043 ± 0.0359 |

![Biến thiên độ chính xác, IoU15 và localization theo ngân sách (B32, 3 seeds)](../assets/plantseg-focused-v1/analysis/budget_behaviour_b32.png)

### 4.6. Ảnh hưởng của profiling batch (`B4`, `B8`, `B16`, `B32`, `B64`)

| Cấu hình | B32 mean acc | B4 mean acc | B8 mean acc | B16 mean acc | B64 mean acc |
| --- | --- | --- | --- | --- | --- |
| FP32 | 0.6739 | 0.6739 | 0.6739 | 0.6739 | 0.6739 |
| W8A8 | 0.5308 | 0.5308 | 0.5308 | 0.5308 | 0.5308 |
| XAI-MPQ 0.65 | 0.5254 | 0.5254 | 0.5272 | 0.5290 | 0.5163 |
| XAI-MPQ 0.50 | 0.2699 | 0.2736 | 0.2663 | 0.2699 | 0.2736 |
| XAI-MPQ 0.45 | 0.2536 | 0.2536 | 0.2536 | 0.2536 | 0.2536 |
| XAI-MPQ 0.40 | 0.2518 | 0.2518 | 0.2518 | 0.2518 | 0.2518 |
| XAI-MPQ 0.35 | 0.1214 | 0.1196 | 0.1178 | 0.1178 | 0.1178 |

Chi tiết audit theo batch nằm tại [batch_invariance.csv](../assets/plantseg-focused-v1/batch_invariance.csv) và [profile_cost_batch_differences.csv](../assets/plantseg-focused-v1/analysis/profile_cost_batch_differences.csv).

## 5. Phân bổ bit thực tế của XAI-MPQ (B32)

Bit plan B32 gốc của [seed 42](../assets/plantseg-focused-v1/train42_sample42/profile_b32/bit_plans.json), [seed 43](../assets/plantseg-focused-v1/train43_sample42/profile_b32/bit_plans.json), [seed 44](../assets/plantseg-focused-v1/train44_sample42/profile_b32/bit_plans.json).

| Cấu hình | Layer W2/W4/W8 theo seed 42; 43; 44 | % weight W2 | % weight W4 | % weight W8 |
| --- | --- | --- | --- | --- |
| W8A8 | 0/0/64; 0/0/64; 0/0/64 | 0.0000 | 0.0000 | 100.0000 |
| XAI-MPQ 0.65 | 1/15/48; 0/16/48; 1/17/46 | 0.0275 | 75.0326 | 24.9399 |
| XAI-MPQ 0.50 | 3/20/41; 4/18/42; 2/25/37 | 34.9164 | 54.7384 | 10.3452 |
| XAI-MPQ 0.45 | 6/19/39; 6/19/39; 6/20/38 | 51.4362 | 40.6364 | 7.9274 |
| XAI-MPQ 0.40 | 11/20/33; 11/19/34; 10/23/31 | 66.2979 | 29.0752 | 4.6269 |
| XAI-MPQ 0.35 | 16/27/21; 17/23/24; 17/20/27 | 82.2048 | 15.9023 | 1.8929 |

![Tỷ lệ tham số theo bit của XAI-MPQ ở B32](../assets/plantseg-focused-v1/analysis/bit_allocation_b32.png)

## 6. Saliency map và localization overlay (seed 42, B32)

Tám ảnh đầu cố định của tập test XAI. Hình `heatmaps.png` gồm Input / FP32 Grad-CAM / Candidate Grad-CAM (target FP32); hình `localization_overlay.png` gồm ảnh gốc, mask bệnh ground truth và Grad-CAM overlay (target ground truth).

### 6.1. FP32

![FP32 so với FP32, seed 42 B32](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/fp32/heatmaps.png)

![FP32 so với mask bệnh PlantSeg](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/fp32/localization_overlay.png)

### 6.2. W8A8

![W8A8 so với FP32, seed 42 B32](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/uniform_w8a8/heatmaps.png)

![W8A8 so với mask bệnh PlantSeg](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/uniform_w8a8/localization_overlay.png)

### 6.3. XAI-MPQ 0.65

![XAI-MPQ 0.65 so với FP32, seed 42 B32](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.65/heatmaps.png)

![XAI-MPQ 0.65 so với mask bệnh PlantSeg](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.65/localization_overlay.png)

### 6.4. XAI-MPQ 0.50

![XAI-MPQ 0.50 so với FP32, seed 42 B32](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.50/heatmaps.png)

![XAI-MPQ 0.50 so với mask bệnh PlantSeg](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.50/localization_overlay.png)

### 6.5. XAI-MPQ 0.45

![XAI-MPQ 0.45 so với FP32, seed 42 B32](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.45/heatmaps.png)

![XAI-MPQ 0.45 so với mask bệnh PlantSeg](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.45/localization_overlay.png)

### 6.6. XAI-MPQ 0.40

![XAI-MPQ 0.40 so với FP32, seed 42 B32](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.40/heatmaps.png)

![XAI-MPQ 0.40 so với mask bệnh PlantSeg](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.40/localization_overlay.png)

### 6.7. XAI-MPQ 0.35

![XAI-MPQ 0.35 so với FP32, seed 42 B32](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.35/heatmaps.png)

![XAI-MPQ 0.35 so với mask bệnh PlantSeg](../assets/plantseg-focused-v1/train42_sample42/profile_b32/evaluation/xai_aware_budget0.35/localization_overlay.png)

## 7. Nguồn và provenance

- [Bảng nguồn 105 dòng](../assets/plantseg-focused-v1/study_results.csv)
- [Chênh lệch so với FP32](../assets/plantseg-focused-v1/paired_vs_fp32.csv)
- [Đối chiếu plan và accuracy theo batch](../assets/plantseg-focused-v1/batch_invariance.csv)
- [Protocol](../assets/plantseg-focused-v1/protocol.json) · [Manifest dữ liệu](../assets/plantseg-focused-v1/plantseg_manifest.json) · [Audit báo cáo](../assets/plantseg-focused-v1/analysis/report_audit.json)
- [Mean và SD B32](../assets/plantseg-focused-v1/analysis/summary_b32_across_seeds.csv) · [Runtime/VRAM](../assets/plantseg-focused-v1/analysis/profile_runtime.csv) · [Manifest SHA256](../assets/plantseg-focused-v1/snapshot_manifest.json)
- Checkpoint SHA256:
  - Seed 42: `cf9c8cf3eca9515b617d74ed5cf5797ff00bd710aeea924c8201fc21f718604a`
  - Seed 43: `8decb59306bb4e609a0208e15264f886a8dfe0b198fffd17ce696397064b99b5`
  - Seed 44: `841b6b65b11f3baea9258c352bf931fd40fdfe119d83382194f638e71086019a`

## Phụ lục A. Thời gian và bộ nhớ profiling (trung bình 3 seeds)

| Batch | Tổng seconds trung bình | Phút | Peak allocated VRAM MiB | Phạm vi XAI |
| --- | --- | --- | --- | --- |
| 32 | 3315.9581 | 55.2660 | 557.7969 | Đo Grad-CAM choices |
| 4 | 2145.5607 | 35.7593 | 123.7969 | Tái sử dụng Grad-CAM choices |
| 8 | 1898.3097 | 31.6385 | 180.9053 | Tái sử dụng Grad-CAM choices |
| 16 | 1863.6671 | 31.0611 | 296.0625 | Tái sử dụng Grad-CAM choices |
| 64 | 1881.0529 | 31.3509 | 984.8115 | Tái sử dụng Grad-CAM choices |

## Phụ lục B. Kết quả riêng từng seed tại B32

| Seed | Cấu hình | Estimated bytes | Accuracy | Macro-F1 | IoU15 | RMA | Pointing Game |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | FP32 | 16957336 | 0.6576 | 0.6282 | 1.0000 | 0.3101 | 0.4375 |
| 42 | W8A8 | 4479912 | 0.6196 | 0.5740 | 0.4523 | 0.2982 | 0.3906 |
| 42 | XAI-MPQ 0.65 | 2907864 | 0.6304 | 0.5998 | 0.4558 | 0.2927 | 0.3984 |
| 42 | XAI-MPQ 0.50 | 2238072 | 0.2391 | 0.2190 | 0.2137 | 0.2596 | 0.3359 |
| 42 | XAI-MPQ 0.45 | 2015640 | 0.2446 | 0.2257 | 0.1919 | 0.2535 | 0.2891 |
| 42 | XAI-MPQ 0.40 | 1790248 | 0.2337 | 0.1991 | 0.1785 | 0.2753 | 0.3750 |
| 42 | XAI-MPQ 0.35 | 1567752 | 0.1576 | 0.1255 | 0.1244 | 0.2342 | 0.1875 |
| 43 | FP32 | 16957336 | 0.7011 | 0.6822 | 1.0000 | 0.3081 | 0.4844 |
| 43 | W8A8 | 4479912 | 0.3533 | 0.3295 | 0.2740 | 0.2769 | 0.3203 |
| 43 | XAI-MPQ 0.65 | 2908296 | 0.3750 | 0.3341 | 0.2656 | 0.2740 | 0.3594 |
| 43 | XAI-MPQ 0.50 | 2239932 | 0.2500 | 0.2200 | 0.1731 | 0.2402 | 0.2891 |
| 43 | XAI-MPQ 0.45 | 2015640 | 0.2446 | 0.1890 | 0.1666 | 0.2196 | 0.2031 |
| 43 | XAI-MPQ 0.40 | 1791528 | 0.2500 | 0.1637 | 0.1451 | 0.2142 | 0.1719 |
| 43 | XAI-MPQ 0.35 | 1567872 | 0.1033 | 0.0857 | 0.1116 | 0.2221 | 0.2047 |
| 44 | FP32 | 16957336 | 0.6630 | 0.6421 | 1.0000 | 0.3287 | 0.4219 |
| 44 | W8A8 | 4479912 | 0.6196 | 0.5893 | 0.3493 | 0.3103 | 0.4063 |
| 44 | XAI-MPQ 0.65 | 2911860 | 0.5707 | 0.5489 | 0.3419 | 0.3162 | 0.3984 |
| 44 | XAI-MPQ 0.50 | 2239204 | 0.3207 | 0.2493 | 0.1939 | 0.2529 | 0.2734 |
| 44 | XAI-MPQ 0.45 | 2015784 | 0.2717 | 0.2349 | 0.1723 | 0.2488 | 0.1875 |
| 44 | XAI-MPQ 0.40 | 1791780 | 0.2717 | 0.2407 | 0.1607 | 0.2582 | 0.2578 |
| 44 | XAI-MPQ 0.35 | 1567172 | 0.1033 | 0.0864 | 0.1040 | 0.2100 | 0.1953 |

Dữ liệu đầy đủ 105 dòng được lưu trong [study_results.csv](../assets/plantseg-focused-v1/study_results.csv).
