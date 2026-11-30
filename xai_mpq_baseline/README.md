# MobileNetV3: XAI-aware mixed-precision baseline

Mã nguồn tái lập thực nghiệm XAI-MPQ trên MobileNetV3-Large với hai notebook Colab:

- `COLAB_PlantVillage_XAI_MPQ.ipynb`: PlantVillage 38 lớp (uniform PTQ, LAMP-Q native, Accuracy-only và XAI-MPQ).
- `COLAB_PlantSeg_Focused_MPQ.ipynb`: PlantSeg 10 lớp ảnh thực địa có mask vết bệnh (FP32, W8A8 và XAI-MPQ qua 5 mức trần ngân sách).

## Chạy trên Colab

1. Chọn runtime GPU. Mở một notebook bằng **Upload notebook** trong Colab.
2. Chạy cell khởi tạo. Mặc định mount Google Drive để lưu kết quả bền vững.
   Nếu chưa có mã nguồn trong Drive, cell yêu cầu upload **`xai_mpq_colab.zip`**.
   Không upload riêng các notebook cũ hoặc dataset thủ công.
3. Chạy cell cài thư viện. Colab dùng `requirements-colab.txt` và `colab_setup.py`
   để giữ nguyên bộ torch/torchvision/torchaudio/triton có sẵn. `requirements.txt`
   dành cho môi trường local, không dùng trực tiếp trong notebook Colab.
   Nếu cell dừng với thông báo **Dependencies changed**, chọn **Runtime → Restart
   session**; sau đó chạy lại cell khởi tạo và cell cấu hình. Có thể bỏ qua cell cài
   đặt trong cùng VM. Khi tạo VM mới, phải cài dependency lại.
4. FP32 training chọn checkpoint bằng validation; sau đó calibration, sensitivity
   profiling, phân bổ bit, validation/freeze, cuối cùng mới evaluation trên test.
5. Các cell batch-size sweep, cascading randomisation và latency là riêng biệt,
   có hướng dẫn trong notebook. Chạy các cell này để hoàn tất protocol nghiên cứu.

Không cần chạy hai dataset đồng thời trên một GPU. Mỗi dataset có checkpoint riêng.
Chưa có checkpoint/dataset/kết quả thực nghiệm kèm theo gói mã nguồn này.

### Nếu import torch báo TORCH_LIBRARY triton đăng ký hai lần

Kernel có thể đang giữ native library cũ sau khi pip đổi phiên bản, hoặc import
torch trước đó đã lỗi và để lại trạng thái dở. Chọn **Runtime → Restart session**,
chạy lại cell khởi tạo rồi thử cell cấu hình; không cài lại thư viện trong bước này.
Nếu vẫn lỗi ngay sau restart, chọn **Disconnect and delete runtime** để lấy VM sạch,
rồi dùng notebook/setup mới. Không sửa `torch/library.py` hoặc đổi TORCH_LIBRARY
thành TORCH_LIBRARY_FRAGMENT: thông báo đó dành cho tác giả custom operators.

## Dữ liệu và tái lập

| Dataset | Nguồn cố định | Chia dữ liệu |
| --- | --- | --- |
| PlantVillage | `GVJahnavi/PlantVillage_dataset` | Giữ split test nguồn; tách validation 10% phân tầng từ train nguồn |
| Beans | `AI-Lab-Makerere/beans` | Giữ train / validation / test của nguồn |

Commit Hugging Face được resolve rồi lưu trong manifest ở lần đầu, dùng lại đúng
commit khi tiếp tục. Kiểm tra class mapping giữa các split. Calibration là 512 ảnh
train, lấy cân bằng không hoàn lại; XAI profiling là tập con train calibration.
Mọi danh sách ảnh được lưu. Calibration có thể trùng train, không trùng validation/test.
XAI test lấy cân bằng tối đa 512 ảnh; Beans dùng tối đa toàn bộ 128 ảnh test, không nhân bản.

Mặc định tự làm sạch ảnh RGB trùng tuyệt đối, sau đó audit xác nhận không còn leakage:
giữ nguyên test nguồn; loại bản sao trùng test khỏi train/validation; giữ một đại diện
cho mỗi ảnh trùng trong dữ liệu phát triển. Với Beans, validation nguồn được ưu tiên
trước train. Với PlantVillage, làm sạch train nguồn **trước khi tách validation**.
Nhóm ảnh có nhãn mâu thuẫn bị loại khỏi train/validation; không tự đổi nhãn test.
`deduplication_report.json` ghi từng ảnh bị loại và lý do; `duplicate_audit.json`
ghi kiểm tra sau làm sạch; `image_content_index.json` cache hash theo revision/fingerprint
để không phải giải mã lại toàn bộ ảnh khi resume. Nếu test nguồn có ảnh trùng nội bộ
hoặc nhóm nhãn mâu thuẫn, giữ nguyên và ghi rõ trong báo cáo, cần xem xét khi công bố
và tính bất định theo ảnh. **Chưa bảo đảm độc lập theo cây/lá/chủ thể hoặc ảnh gần trùng**;
dHash được xuất để rà soát, nguồn không có group IDs.

Bản sửa làm sạch dữ liệu dùng output_dir mặc định `*_seed42_v2`, tránh reuse checkpoint
và source manifest từ bản v1. Runtime mới có thể cần tải lại dataset; restart session
trên cùng VM thường tận dụng được cache đã tải. Dataset gốc trên Hugging Face không bị sửa.

Đã kiểm tra bước chuẩn bị trên **dữ liệu thật** ngày 05/11/2026:

| Dataset/revision | Train sau làm sạch/tách | Validation | Test giữ nguyên | Bản sao loại khỏi development | Trùng RGB giữa các split sau làm sạch |
| --- | ---: | ---: | ---: | ---: | ---: |
| PlantVillage `b145ef8c3e36ef8ed9e5fcc6ae53f2347e1074dc` | 38.896 | 4.323 | 10.878 | 284 (89 nội bộ, 195 trùng test) | 0 |
| Beans `27aa014ce09b193e1a6f58112d4a66e0eddb69c5` | 1.034 | 133 | 128 | 0 | 0 |

PlantVillage test nguồn có 3 bản sao nội bộ được giữ nguyên và ghi trong báo cáo.
Đây là kiểm chứng chuẩn bị dữ liệu trên CPU; chưa phải kết quả training/evaluation GPU.

Seed mặc định 42, calibration/profiling B32; XAI, latency B1. Classification dùng
B32 để tăng throughput, không dùng số này làm latency B1. Các cell sweep khảo sát
B16/32/64, có thể thêm 4/8. Giữ nguyên 512 ảnh, activation ranges và checkpoint.
Hessian dùng loss trung bình theo mẫu, weighted theo số mẫu mỗi batch; Rademacher
vectors được giữ nguyên giữa các batch/batch sizes. Không tự thay Hessian bằng Fisher.
Augmentation training có lưu RNG khi resume; resume với worker multiprocessing không
được bảo đảm bitwise giống runtime cũ. Một seed chưa đủ cho kết luận cuối paper:
chạy các output_dir/seed độc lập khi có ngân sách.

## Các nhánh thí nghiệm

| Nhánh | Phương pháp và phạm vi |
| --- | --- |
| FP32 | Một checkpoint cố định cho mỗi dataset |
| Uniform W2/W4/W8 A8 | Đối chứng giảm bit đồng loạt, mô phỏng |
| LAMP-Q native bitspace/rule | SQNR, C4/C16 theo paper ICEIC 2025; W4/8/16, A8; ưu tiên W16 nếu cả hai ngưỡng thỏa |
| Accuracy-only MPQ | ILP với accuracy drop, cùng không gian bit/ngân sách với đề xuất |
| XAI-aware MPQ (XAI-MPQ) | ILP với accuracy drop + Grad-CAM IoU drift, W2/4/8 |

LAMP-Q native: reference F' = W32/A8; perturb một layer weight, giữ layer khác W32.
SQNR được tính tại **network output logits**, `10 log10(mean_i(signal_i/noise_i))`.
C16 dùng SQNR16 ở mẫu số. Paper thresholds gamma4=.01, gamma16=-.005.
Đây là adaptation trên timm + quantizer chung, không tuyên bố tái lập toàn bộ
CVNets/ImageNet hoặc kết quả gốc. Parameter ratio tính trên các trọng số được phân bổ bit.

Joint score chuẩn hóa min/max riêng hai thành phần trên toàn bộ layer/bit entries;
accuracy improvement clamp 0 ở cost nhưng vẫn lưu raw drop. Map không hợp lệ nhận
penalty drift=1 trong profiling. `xai_weight=.5` là cấu hình khởi đầu, không phải tối ưu
đã được chứng minh. ILP đảm bảo tối ưu cho **surrogate cộng dồn**, không bảo đảm tối ưu
accuracy/XAI thật khi nhiều layer cùng nén. Validation của mô hình ghép là cần thiết.
Không cố định SE luôn được INT2; mọi Conv/Linear đều được đo/ghi bit rõ ràng.

Ngân sách mặc định bằng 50/65/80% estimated W8 model-state footprint; bao gồm phần
FP32 không nén và quantizer metadata. Infeasible được ghi rõ. Notebook mặc định
đánh giá các nhánh budget65% cùng các mốc tham chiếu; có thể chốt `all_budgets=True`
**trước lần test đầu**. LAMP-Q native có ngân sách riêng, không coi là matched-budget.

## Quantization và XAI

Đây là **fake quantization**, không phải kernel integer chạy thật:

- Weight symmetric per-output-channel; signed codebook `[-qmax,+qmax]`.
- Input từng Conv/Linear: affine per-tensor A8 min/max từ calibration FP32.
- BN, pooling, residual add, nonlinear ops, biases vẫn FP32; ranges cố định giữa nhánh.
- Forward activation được round/clamp; backward dùng **identity STE**, là surrogate
  gradient của quantized forward. Phải khai báo hạn chế này khi diễn giải Grad-CAM.
- Grad-CAM sử dụng activation và gradient của đúng nhánh; không ghép gradient FP32
  với activation lượng tử. Tự xác định stage backbone cuối có HxW>1; không dùng
  `conv_head` 1x1 sau global pooling.

Chưa xuất ONNX: ONNX Runtime INT8 là đối chứng triển khai riêng trong tương lai,
không được dùng để tuyên bố tốc độ INT2/INT4 cho simulator hiện tại. Hàm benchmark
đo logits-only, đồng bộ CUDA, warm-up, B1; kết quả là latency simulator.
Estimated bytes là payload packed **ước tính**, gồm weight/bias/BN/buffers/scales;
file `.pt` vẫn chứa tensor float, không phải artifact đã pack low-bit.

## Metrics/protocol

- Chính: Cosine, Spearman, exact top-15% IoU; Deletion AUC (thấp tốt), Insertion AUC
  (cao tốt), target softmax probability. Drift dùng cùng target = FP32 predicted class.
- Deletion/insertion chạy bằng **đúng mô hình đang được giải thích**. Baseline là
  normalized zero = ImageNet mean RGB; 20 bước, xóa toàn bộ channel tại pixel,
  gồm endpoints 0/100%. Đây là lựa chọn perturbation cần sensitivity study khi viết paper.
- Bổ sung: Quantus 0.6.0 **AvgSensitivity**, **Sparseness/Gini**, trên tập con cố định
  32 ảnh đầu của danh sách XAI đã xáo trộn phân tầng; loại map hằng và báo số mẫu hợp lệ.
  Noise uniform ±.02 **đơn vị input đã normalize**, 10 lần; không tự clip input về RGB.
  Map ban đầu hợp lệ vẫn có thể thành zero/hằng sau perturbation. Bản sửa đánh giá
  riêng từng ảnh: giữ Gini ban đầu, ghi AvgSensitivity=null nếu gặp map nhiễu không
  hợp lệ, báo `quantus_degenerate_perturbation_rate`. Không thêm noise vào attribution
  hoặc tắt assert. Seed nhiễu theo input/target/seed, độc lập việc ảnh khác bị loại.
  CI/mean tính trên mẫu hợp lệ; luôn đọc cùng valid counts và failure rate.
- Cascading Model Parameter Randomisation Test có cell riêng, tối đa 100 ảnh,
  Conv/Linear theo thứ tự output→input; giữ activation ranges, re-quantize weight sau
  randomization. Test này được hiện thực tường minh, **không gắn nhãn Quantus MPRT**.
- Map zero/constant: báo failure rate; không gán Cosine/IoU=1 hoặc Spearman=0 tùy ý.
  Drift/faithfulness không hợp lệ = null; báo valid counts. IoU ties dùng stable exact-k.
- Báo metrics trên toàn tập con và nhóm cả FP32/quantized cùng đúng; thêm IoU10/20
  kiểm tra độ nhạy k. Bootstrap CI95 theo ảnh, chưa bao gồm bất định do seed training.
- Không tự tạo mask ExG rồi coi là ground truth. BLR/ROI metrics chưa bật vì chưa có
  mask đã kiểm chứng. Không dùng Xpression composite thay thế các metric độc lập.

## Kết quả xuất ra và tiếp tục chạy

`config.json`, `environment.json`, `data_manifest.json`, duplicate audit;
checkpoint best/last + training history; calibration; profile JSON lưu sau mỗi layer;
bit plans JSON/CSV; validation results; frozen evaluation; classification/per-image CSV,
curves JSON, CI95 summaries, heatmap PNG; randomisation CSV và simulator latency JSON.

Chạy lại cùng config/output_dir để nạp checkpoint và tiếp tục profiling/evaluation.
Một layer profiling dở hoặc một nhánh evaluation dở sẽ chạy lại; kết quả hoàn tất được
reuse. Đổi config/seed/dataset/hyperparameters phải dùng output_dir mới. Không chọn
bit/hyperparameters sau khi xem test rồi coi test vẫn độc lập.

## Kiểm thử

### Tiếp tục cell 9 sau lỗi Quantus all-zero attribution

Nếu `exp` vẫn còn trong kernel, **không restart** và không chạy lại cell 1–8.
Upload `xai_mpq_evaluation_fix.zip` bằng cell sau; chỉ ba file evaluation được thay:

```python
import io, zipfile, runpy
from google.colab import files
uploaded = files.upload()  # chọn xai_mpq_evaluation_fix.zip
with zipfile.ZipFile(io.BytesIO(uploaded['xai_mpq_evaluation_fix.zip'])) as z:
    expected = {'xai_mpq/explanations.py', 'xai_mpq/experiment.py', 'resume_evaluation.py'}
    assert set(z.namelist()) == expected
    for name in expected:
        (SOURCE / name).write_bytes(z.read(name))
results = runpy.run_path(str(SOURCE / 'resume_evaluation.py'))['resume'](exp)
```

Checkpoint/profiling/bit plans và classification/512-image curves đã hoàn tất được
giữ nguyên. Các nhánh đã có summary chỉ tính lại **Quantus subset** để thống nhất
protocol và thêm failure-rate; lưu `quantus_before_guard.json` để truy vết. Nhánh
chưa có summary sẽ chạy lại nhánh đó. Ghi `evaluation_resume_patch.json` tách biệt
source manifest ban đầu. Không ghi đè provenance hay tự cho phép đổi thuật toán nén.

Nếu kernel đã mất, sau mount Drive/import dependencies, có thể phục hồi evaluation
bằng `resume(output_dir=OUTPUT_HOME / 'plantvillage_seed42_v2')` (hoặc Beans) từ
script trên. Nó chỉ cho phép thay hai file evaluation, yêu cầu FP32 training đã hoàn
tất, kiểm tra frozen checkpoint/config và nạp trọng số cũ, không huấn luyện lại.

Python 3.13, torch2.8 CPU được dùng cho kiểm thử cục bộ; Colab GPU thực nghiệm là
bước tiếp theo. Chạy `python -m pytest tests -q` từ thư mục này (cài thêm pytest).
Cài `pip install -r requirements-dev.txt` nếu cần chạy bộ kiểm thử.
Tests kiểm tra stratification/leakage, quantizer/STE, HVP trên quadratic và MobileNetV3
thật, batch weighting, ILP so với brute force, LAMP-Q denominator/precedence,
Grad-CAM, faithfulness endpoints, Quantus integration, MPRT không sửa mô hình gốc,
và pipeline synthetic end-to-end. Không dùng số liệu synthetic làm kết quả paper.

Tham khảo: LAMP-Q DOI `10.1109/ICEIC64972.2025.10879604`;
[Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus).
