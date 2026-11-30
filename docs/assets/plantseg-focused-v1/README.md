# PlantSeg Focused

Snapshot phục vụ [báo cáo PlantSeg Focused](../../reports/BAO_CAO_KET_QUA_Focused.md) cho `fp32`, `uniform_w8a8` và `xai_aware` (`XAI-MPQ`) qua 3 training seeds (`42`, `43`, `44`), 5 profiling batches (`b4`, `b8`, `b16`, `b32`, `b64`) và 5 mức trần dung lượng (`0.65`, `0.50`, `0.45`, `0.40`, `0.35`).

- [Báo cáo](../../reports/BAO_CAO_KET_QUA_Focused.md)
- [Bảng nguồn 105 dòng](study_results.csv)
- [Manifest SHA256](snapshot_manifest.json)
- [Kiểm tra số liệu](analysis/report_audit.json)

Folder `analysis/` chứa số liệu tổng hợp và hai biểu đồ (`bit_allocation_b32.png`, `budget_behaviour_b32.png`). Bảng chính dùng B32 và mean ± sample SD trên ba training seed 42/43/44.
