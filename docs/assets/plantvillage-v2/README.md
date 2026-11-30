# Snapshot PlantVillage — seed42 v2

**Run gốc:** `plantvillage_seed42_v2`.

Snapshot phục vụ đọc và kiểm chứng [báo cáo 7 nhánh PlantVillage](../../reports/BAO_CAO_KET_QUA.md) trực tiếp trên GitHub. Các nhánh trong snapshot gồm `fp32`, `uniform_w2a8`, `uniform_w4a8`, `uniform_w8a8`, `lampq_native_w4_8_16a8`, `accuracy_only_budget0.65`, và `xai_aware_budget0.65`.

## Nội dung

- [results.csv](results.csv), [results.json](results.json): metrics tổng hợp của 7 nhánh.
- [config.json](config.json), [environment.json](environment.json), [frozen_evaluation.json](frozen_evaluation.json): cấu hình, môi trường và checkpoint/plan đã khóa.
- [bit_plans.json](bit_plans.json), [profile_b32.json](profile_b32.json), [validation_results.csv](validation_results.csv): phân bổ bit, profiling và validation.
- [data_manifest.json](data_manifest.json), [deduplication_report.json](deduplication_report.json), [duplicate_audit.json](duplicate_audit.json): nguồn dữ liệu, danh sách ảnh và làm sạch.
- `evaluation/<method>/`: heatmap, per-image CSV, classification CSV, summary và Quantus cho từng nhánh.
- [snapshot_manifest.json](snapshot_manifest.json): danh sách file, byte size và SHA256.

Không kèm `fp32_best.pt`, `fp32_last.pt`, dataset, image-content cache hoặc `gallery.pt`. SHA checkpoint được giữ trong metadata để xác định mô hình tham chiếu.

## Lưu ý khi diễn giải

Đây là thí nghiệm một dataset, một training seed, một ngân sách mục tiêu (`0.65`); `lampq_native_w4_8_16a8` là bản adaptation theo rule/bitspace W4/8/16 trên cùng simulator timm + input-A8. Các metric invalid/null, valid counts và Quantus degeneracy flags được giữ nguyên. Dung lượng là estimate của simulator, không phải kernel INT2/INT4 triển khai thực tế.
