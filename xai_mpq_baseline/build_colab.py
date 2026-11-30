"""Generate the PlantVillage Colab notebook and a clean upload bundle using stdlib only."""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def notebook(dataset="plantvillage"):
    title = "PlantVillage 38 lớp"
    bootstrap = '''from pathlib import Path
import sys, zipfile
from google.colab import drive, files

USE_DRIVE = True  # giữ checkpoint/results khi Colab ngắt kết nối
if USE_DRIVE:
    drive.mount('/content/drive')
DRIVE_HOME = Path('/content/drive/MyDrive/XAI_MPQ')
candidates = [DRIVE_HOME / 'xai_mpq_baseline', Path('/content/xai_mpq_baseline')]
SOURCE = next((p for p in candidates if (p / 'xai_mpq').is_dir()), None)
if SOURCE is None:
    print('Upload xai_mpq_colab.zip được cung cấp cùng notebook.')
    uploaded = files.upload()
    if 'xai_mpq_colab.zip' not in uploaded:
        raise ValueError('Cần đúng file xai_mpq_colab.zip')
    import io
    destination = Path('/content').resolve()
    with zipfile.ZipFile(io.BytesIO(uploaded['xai_mpq_colab.zip'])) as z:
        for item in z.infolist():
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Unsafe archive path')
        z.extractall(destination)
    SOURCE = Path('/content/xai_mpq_baseline')
sys.path.insert(0, str(SOURCE))
print('Source:', SOURCE)
'''
    cells = [md(f"# MobileNetV3 XAI-aware MPQ — {title}\n\n"
                "Pipeline mới: FP32 → calibration → sensitivity → bit allocation → validation/freeze → test. "
                "**Chọn runtime GPU.** Đọc README trong bundle trước khi dùng số liệu cho paper. "
                "INT2/4/8 ở đây là fake quantization; chưa có số liệu thực nghiệm kèm theo.\n"),
             md("## 1. Kết nối Drive và nạp source\nUpload bundle nếu chưa có source trong Drive."),
             code(bootstrap),
             md("## 2. Cài dependency\nGiữ torch/torchvision/CUDA có sẵn của Colab. "
                "Nếu cell dừng với thông báo Dependencies changed, chọn Runtime → Restart session; "
                "chạy lại cell 1 rồi cell cấu hình (có thể bỏ qua cell cài đặt trong cùng VM). "
                "Không import torch lại trong kernel vừa thay thư viện."),
             code("import runpy\ncolab_setup = runpy.run_path(str(SOURCE / 'colab_setup.py'))\n"
                  "colab_setup['install_for_colab'](SOURCE)\n"),
             md("## 3. Cấu hình cố định trước thí nghiệm\nĐổi tham số phải đổi output_dir. Không dùng test để chọn cấu hình. "
                "Mỗi dataset huấn luyện checkpoint riêng. Mặc định 10 epochs; đây chưa phải cam kết hội tụ."),
             code(f'''import runpy
runpy.run_path(str(SOURCE / 'colab_setup.py'))['require_fresh_kernel']()
import torch
from xai_mpq.config import Config
from xai_mpq.experiment import Experiment

OUTPUT_HOME = DRIVE_HOME / 'runs' if USE_DRIVE else Path('/content/runs')
cfg = Config(dataset='{dataset}', output_dir=str(OUTPUT_HOME / '{dataset}_seed42_v2'),
             seed=42, epochs=10, calibration_size=512, calibration_batch=32,
             profile_xai_size=48, test_xai_size=512, quantus_size=32,
             hessian_probes=4, device='cuda', workers=2)
print(cfg)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG CÓ — đổi runtime')
'''),
             md("## 4. Dataset, tự làm sạch ảnh trùng và split manifest\nLần đầu cần tải dữ liệu và hash ảnh. "
                "Giữ test nguồn; tự loại bản sao khỏi train/validation và loại nhóm nhãn mâu thuẫn khỏi dữ liệu phát triển. "
                "PlantVillage chỉ tách validation sau làm sạch. Báo cáo ảnh bị loại nằm trong deduplication_report.json. "
                "Audit xác nhận không còn ảnh RGB trùng giữa các split; dHash hỗ trợ rà soát gần trùng."),
             code("exp = Experiment(cfg)\nprint({k: len(v) for k, v in exp.datasets.items()})\n"
                  "print(exp.manifest['class_names'])\nprint('HF commit:', exp.manifest['revision'])\n"),
             md("## 5. Fine-tune / nạp checkpoint FP32\nChọn checkpoint bằng validation; không mở test. "
                "Best/last checkpoint và lịch sử được lưu trên Drive. Chạy lại để tiếp tục nếu ngắt kết nối."),
             code("model = exp.train()\nprint('CAM layer:', exp.cam_layer)\nprint('Checkpoint SHA:', exp.checkpoint_sha)\n"),
             md("## 6. Calibration và sensitivity profiling\n512 ảnh train cố định, B32. "
                "Đo accuracy drop, Grad-CAM IoU15 drift (B1) và SQNR (cho mốc LAMP-Q native W4/8/16). "
                "Đây là bước tốn thời gian, lưu sau từng layer."),
             code("scales = exp.calibrate()\nprofile_result = exp.profile()\n"),
             md("## 7. Phân bổ bit và matched-budget controls\nLAMP-Q native rule/bitspace (W4/8/16) là mốc riêng. "
                "Accuracy-only và XAI-aware dùng cùng không gian W2/4/8, A8 và cùng trần ngân sách ILP. "
                "Infeasible được báo rõ; không tự nới budget."),
             code("plans = exp.allocate(profile_result)\n"
                  "for name, p in plans.items():\n    print(name, p['status'], p.get('estimated_bytes'))\n"),
             md("## 8. Validation và khóa tập phương pháp trước test\nMặc định budget65% W8 estimated footprint. "
                "Muốn báo cáo cả 3 ngân sách, đặt all_budgets=True trước khi chạy test đầu tiên. "
                "Validation được lưu cho tất cả cấu hình; không tự chọn theo test."),
             code("frozen = exp.validate_and_freeze(budget_ratio=.65, all_budgets=False)\nprint(frozen['methods'])\n"),
             md("## 9. Test classification + XAI\nClassification trên toàn test; XAI tối đa512 ảnh (Beans≤128). "
                "Cosine/Spearman/IoU15; Deletion/Insertion AUC; Quantus AvgSensitivity/Gini; failure rates và CI95. "
                "Có thể lâu do perturbation curves; chạy lại sẽ bỏ qua nhánh đã hoàn tất. Không dùng kết quả này để retune."),
             code("results = exp.evaluate()\nimport pandas as pd\npd.read_csv(cfg.root / 'results.csv')\n"),
             md("## 10. Khảo sát batch size — chạy riêng\nCùng checkpoint, 512 ảnh và quantizer ranges. "
                "Chỉ thay batching cho classification/Hessian profiling; CAM luôn B1. "
                "Lưu runtime, peak VRAM từng choice và ranking stability; chưa mặc định B32 tối ưu."),
             code("RUN_BATCH_SWEEP = False\nif RUN_BATCH_SWEEP:\n    sweep = exp.batch_sweep((16, 32, 64))  # thêm 4,8 khi cần\n    display(pd.DataFrame(sweep))\n"),
             md("## 11. Parameter randomisation sanity check — chạy riêng\nCascading Conv/Linear output→input, "
                "tối đa100 ảnh phân tầng. Giữ ranges và quantize lại weight sau randomization. "
                "Đây là custom MPRT, không gắn nhãn Quantus MPRT. Chạy FP32 và XAI-aware; tăng số mẫu khi đủ ngân sách."),
             code("RUN_MPRT = False\nif RUN_MPRT:\n    exp.sanity_check('fp32')\n"
                  "    proposed = next(n for n in frozen['methods'] if n.startswith('xai_aware_budget'))\n"
                  "    exp.sanity_check(proposed)\n"),
             md("## 12. Latency simulator B1 — tùy chọn\nLogits-only, warm-up, CUDA synchronize. "
                "Không diễn giải thành speedup kernel INT2/4/8 thực tế."),
             code("RUN_LATENCY = False\nif RUN_LATENCY:\n"
                  "    for name in frozen['methods']:\n        print(exp.benchmark(name))\n"),
             md("## 13. Artifacts\nKết quả được giữ trong output_dir trên Drive: manifest, checkpoint, profiling, "
                "bit plans, validation, frozen methods, CSV/JSON/heatmaps. "
                "Chưa có mask ground truth nên không tự báo BLR/ROI. "
                "Chưa có native INT2/4 hoặc ONNX deployment. Xem README để biết giới hạn phương pháp."),
             code("print('Kết quả:', cfg.root)\nprint('Source và protocol:', SOURCE / 'README.md')\n")]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
             "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def build():
    path = ROOT / "COLAB_PlantVillage_XAI_MPQ.ipynb"
    path.write_text(json.dumps(notebook("plantvillage"), ensure_ascii=False, indent=1), encoding="utf-8")
    archive = ROOT.parent / "xai_mpq_colab.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".md", ".txt", ".ipynb"} and not any(
                    part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT).parts):
                z.write(path, str(Path(ROOT.name) / path.relative_to(ROOT)))
    print(archive)
    # Small hotfix bundle for an already-running Colab exp. No dependency change.
    patch = ROOT.parent / "xai_mpq_evaluation_fix.zip"
    with zipfile.ZipFile(patch, "w", zipfile.ZIP_DEFLATED) as z:
        for relative in ("xai_mpq/explanations.py", "xai_mpq/experiment.py", "resume_evaluation.py"):
            z.write(ROOT / relative, relative)
    print(patch)


if __name__ == "__main__":
    build()
