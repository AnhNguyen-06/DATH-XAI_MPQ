# DATH · XAI-MPQ

**Explanation-Preserving Mixed-Precision Post-Training Quantization for Depthwise-Separable CNNs in Agricultural Edge AI.**

Mã nguồn và kết quả từng lượt thực nghiệm (per-run results) cho nghiên cứu bảo toàn khả năng giải thích (**Grad-CAM**) của **MobileNetV3-Large** sau **mixed-precision post-training quantization (PTQ)** trên hai bộ dữ liệu bệnh cây:

- **PlantVillage** (38 lớp, bối cảnh phòng thí nghiệm): khảo sát hiện tượng explanation drift dưới lượng tử hóa đồng nhất (`W8A8`, `W4A8`, `W2A8`) và đánh giá **XAI-MPQ** tại ngân sách `0.65 × W8A8` so với mốc `LAMP-Q native (W4/8/16)` và `Accuracy-only MPQ`.
- **PlantSeg** (10 lớp bệnh ngô và cà chua thực địa có mask vết bệnh, 3 training seeds `42/43/44`): đánh giá khả năng định vị vết bệnh (`Relevance Mass Accuracy`, `Pointing Game`) của **XAI-MPQ** qua 5 mức trần ngân sách (`0.65`, `0.50`, `0.45`, `0.40`, `0.35`) và 5 profiling batches (`B4/8/16/32/64`).

> **Phạm vi mô phỏng:** Trọng số `W2/W4/W8` (và `W16` cho mốc LAMP-Q native) cùng activation đầu vào `A8` được thực hiện bằng **fake quantization trong PyTorch** với straight-through estimator (STE). Dung lượng báo cáo là **packed-size estimate**, chưa phải số đo latency/năng lượng trên phần cứng biên thực tế.

## Bắt đầu nhanh

- **Chạy thực nghiệm PlantVillage:** [COLAB_PlantVillage_XAI_MPQ.ipynb](xai_mpq_baseline/COLAB_PlantVillage_XAI_MPQ.ipynb)
- **Chạy thực nghiệm PlantSeg (3 seeds, 5 budgets, 5 batches):** [COLAB_PlantSeg_Focused_MPQ.ipynb](xai_mpq_baseline/COLAB_PlantSeg_Focused_MPQ.ipynb)
- **Hướng dẫn protocol, cấu hình và metrics:** [xai_mpq_baseline/README.md](xai_mpq_baseline/README.md)
- **Mục lục báo cáo & kết quả thực nghiệm:** [docs/README.md](docs/README.md)
- **Báo cáo PlantVillage (7 nhánh):** [BAO_CAO_KET_QUA.md](docs/reports/BAO_CAO_KET_QUA.md)
- **Báo cáo PlantSeg (in-the-wild, 3 seeds):** [BAO_CAO_KET_QUA_Focused.md](docs/reports/BAO_CAO_KET_QUA_Focused.md)

## Cấu trúc repository

```text
.
├── README.md
├── .gitignore
├── .gitattributes
├── docs/
│   ├── README.md                           # Tổng hợp báo cáo và snapshot kết quả
│   ├── reports/
│   │   ├── BAO_CAO_KET_QUA.md              # Báo cáo PlantVillage (7 nhánh)
│   │   └── BAO_CAO_KET_QUA_Focused.md      # Báo cáo PlantSeg (FP32, W8A8, XAI-MPQ)
│   └── assets/
│       ├── plantvillage-v2/                # Snapshot CSV/JSON, bit plans và heatmaps PlantVillage
│       └── plantseg-focused-v1/            # Snapshot CSV/JSON, overlays và biểu đồ PlantSeg
└── xai_mpq_baseline/
    ├── README.md
    ├── COLAB_PlantVillage_XAI_MPQ.ipynb
    ├── COLAB_PlantSeg_Focused_MPQ.ipynb
    ├── build_colab.py
    ├── colab_setup.py
    ├── resume_evaluation.py
    ├── requirements*.txt
    ├── scripts/
    │   └── prepare_plantseg.py
    ├── xai_mpq/                            # Data, quantization, profiling, ILP và evaluation
    └── tests/                              # Unit & integration tests (pytest)
```

## Pipeline XAI-MPQ

```text
MobileNetV3-Large pretrained ImageNet
  → fine-tune trên dataset đích và cố định checkpoint FP32 theo validation
  → calibration activation A8 (512 ảnh train)
  → single-layer sensitivity profiling (accuracy drop + Grad-CAM IoU15 drift)
  → giải 0-1 Multiple-Choice Knapsack ILP theo trần ngân sách (PuLP / CBC)
  → khóa cấu hình trên validation trước khi đánh giá test
  → đánh giá classification, Grad-CAM similarity, faithfulness, Quantus và localization (PlantSeg)
```

## Các nhánh thực nghiệm chính trên PlantVillage

| Nhánh | Tiêu chí phân bổ bit | Vai trò |
| --- | --- | --- |
| `fp32` | Không lượng tử hóa | Mốc tham chiếu FP32 |
| `uniform_w2a8` | Toàn bộ Conv/Linear 2-bit; A8 | Đối chứng nén đồng loạt cực thấp |
| `uniform_w4a8` | Toàn bộ Conv/Linear 4-bit; A8 | Đối chứng lượng tử hóa đồng loạt 4-bit |
| `uniform_w8a8` | Toàn bộ Conv/Linear 8-bit; A8 | Mốc lượng tử hóa 8-bit chuẩn |
| `lampq_native_w4_8_16a8` | Quy tắc ngưỡng SQNR (`W4/8/16`, A8) | Mốc tham chiếu mở rộng lên 16-bit trọng số |
| `accuracy_only_budget0.65` | Accuracy drop + ILP (`W2/4/8`, A8) | Ablation chỉ xét suy giảm độ chính xác |
| `xai_aware_budget0.65` | `0.5 × ΔAcc + 0.5 × ΔXAI` + ILP (`W2/4/8`, A8) | Phương pháp đề xuất **XAI-MPQ** |

## Chạy trên Google Colab

1. Clone repository:

   ```bash
   git clone https://github.com/AnhNguyen-06/DATH-XAI_MPQ.git
   cd DATH-XAI_MPQ
   ```

2. Upload thư mục `xai_mpq_baseline/` lên Google Drive tại `MyDrive/XAI_MPQ/xai_mpq_baseline/`.
3. Mở [COLAB_PlantVillage_XAI_MPQ.ipynb](xai_mpq_baseline/COLAB_PlantVillage_XAI_MPQ.ipynb) hoặc [COLAB_PlantSeg_Focused_MPQ.ipynb](xai_mpq_baseline/COLAB_PlantSeg_Focused_MPQ.ipynb) bằng Google Colab với runtime **GPU NVIDIA (T4)**.
4. Chạy các cell theo thứ tự: kết nối Drive → cài đặt dependency (chọn *Restart session* nếu được yêu cầu) → train/load FP32 → calibration → profiling → ILP allocation → evaluation.

## Kiểm thử cục bộ (Local Tests)

```bash
python -m pip install -r xai_mpq_baseline/requirements-dev.txt
python -m pytest xai_mpq_baseline/tests -q
```

Bộ kiểm thử bao gồm kiểm tra chia dữ liệu/lọc ảnh trùng, fake quantizer & STE, ILP đối chiếu brute-force, quy tắc LAMP-Q native, Grad-CAM, faithfulness curves, Quantus degenerate-map guard, MPRT, pipeline synthetic end-to-end và kiểm tra cú pháp các notebook Colab.

## Tham khảo

- **MobileNetV3:** A. Howard et al., *Searching for MobileNetV3*, ICCV 2019.
- **Grad-CAM:** R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, ICCV 2017.
- **LAMP-Q:** W. Yoon et al., *Layer Sensitivity-Aware Mixed-Precision Quantization for MobileNetV3*, ICEIC 2025, [DOI](https://doi.org/10.1109/ICEIC64972.2025.10879604).
- **Quantus:** A. Hedström et al., *Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural Network Explanations and Beyond*, JMLR 2023.
- **PlantSeg:** T. Wei et al., *PlantSeg: A Large-Scale In-the-Wild Dataset for Plant Disease Segmentation*, arXiv:2409.04038, 2024.
