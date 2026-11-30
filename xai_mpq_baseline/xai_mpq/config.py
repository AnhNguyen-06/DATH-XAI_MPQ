from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    dataset: str = "plantvillage"
    output_dir: str = "./runs/plantvillage_seed42"
    seed: int = 42
    model_name: str = "mobilenetv3_large_100"
    image_size: int = 224
    epochs: int = 10
    train_batch: int = 32
    calibration_batch: int = 32
    eval_batch: int = 32  # classification throughput only; XAI/latency use B=1
    workers: int = 2
    lr: float = 0.0005
    calibration_size: int = 512
    profile_xai_size: int = 48
    test_xai_size: int = 512  # capped by split size (Beans: <=128)
    quantus_size: int = 32
    mprt_size: int = 100
    hessian_probes: int = 4
    activation_bits: int = 8
    candidate_bits: tuple = (2, 4, 8)
    profile_batch_sizes: tuple = (16, 32, 64)
    budget_ratios: tuple = (0.50, 0.65, 0.80)  # vs estimated W8 model state
    xai_weight: float = 0.5
    topk: float = 0.15
    curve_steps: int = 20
    noise_samples: int = 10
    noise_radius: float = 0.02  # normalized input units; not raw RGB
    bootstrap_repeats: int = 1000
    # No ROI scores without independent, trustworthy masks.
    audit_duplicates: bool = True
    revision: str | None = None  # resolved to immutable HF commit on first run
    device: str = "cuda"
    # Local dataset support (e.g., PlantSeg)
    data_root: str | None = None  # folder holding manifest.csv for local datasets
    pretrained: bool = True  # ImageNet weights for the FP32 fine-tune (False only in tests)
    activation_calibration: str = "minmax"  # "minmax" or "percentile"
    activation_percentile: float = 99.99

    def __post_init__(self):
        if self.dataset not in {"plantvillage", "beans", "plantseg"}:
            raise ValueError("dataset must be plantvillage, beans, or plantseg")
        if self.dataset == "plantseg" and not self.data_root:
            raise ValueError("Local datasets need data_root containing manifest.csv")
        if self.activation_calibration not in {"minmax", "percentile"}:
            raise ValueError("activation_calibration must be minmax or percentile")
        if not 50 < self.activation_percentile <= 100:
            raise ValueError("activation_percentile must be in (50, 100]")
        if not 0 < self.topk < 1 or not 0 <= self.xai_weight <= 1:
            raise ValueError("invalid topk / xai_weight")
        if self.topk != 0.15:
            raise ValueError("Main metric is fixed IoU15; IoU10/20 are evaluated as sensitivity checks")
        if self.activation_bits != 8:
            raise ValueError("This controlled baseline fixes activation at 8 bits")
        if any(b not in (2, 4, 8) for b in self.candidate_bits):
            raise ValueError("Common comparison uses W2/4/8")

    @property
    def root(self):
        return Path(self.output_dir)

    def to_dict(self):
        return asdict(self)
