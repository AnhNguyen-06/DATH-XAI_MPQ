import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import ClassLabel, Dataset, DatasetDict, Features, Image
from PIL import Image as PILImage

from xai_mpq.config import Config
from xai_mpq.data import prepare_data
from xai_mpq.experiment import Experiment

from test_scientific_protocol import TinyNet


def fake_data(label="labels", classes=3, counts=(18, 6, 6)):
    features = Features({"image": Image(), label: ClassLabel(names=[f"class{i}" for i in range(classes)])})
    rng = np.random.default_rng(14)
    return DatasetDict({s: Dataset.from_dict({"image": [PILImage.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        for i in range(n)], label: [i % classes for i in range(n)]}, features=features)
        for s, n in zip(("train", "validation", "test"), counts)})


def test_full_synthetic_pipeline_train_resume_profile_allocate_quantus_evaluate(monkeypatch, tmp_path):
    raw = fake_data()
    monkeypatch.setattr("xai_mpq.data.load_dataset", lambda *a, **k: raw)
    monkeypatch.setattr("xai_mpq.experiment.timm.create_model", lambda *a, **k: TinyNet(k["num_classes"]))
    cfg = Config(dataset="beans", output_dir=str(tmp_path), device="cpu", workers=0,
                 image_size=16, epochs=1, train_batch=6, calibration_batch=3, eval_batch=3,
                 calibration_size=6, profile_xai_size=3, test_xai_size=3,
                 quantus_size=2, noise_samples=2, hessian_probes=2, curve_steps=2,
                 budget_ratios=(.9,), bootstrap_repeats=20, revision="synthetic-commit")
    exp = Experiment(cfg)
    exp.train()
    state = {k: v.clone() for k, v in exp.model.state_dict().items()}
    exp.calibrate()
    profile = exp.profile()
    assert len(profile["calibration_ids"]) == 6
    plans = exp.allocate(profile)
    assert any(k.startswith("xai_aware") for k in plans)
    frozen = exp.validate_and_freeze(budget_ratio=.9)
    results = exp.evaluate()
    assert len(results) == len(frozen["methods"])
    assert all(torch.equal(v, exp.model.state_dict()[k]) for k, v in state.items())
    assert all(r["test_n"] == 6 and r["xai_n"] == 3 for r in results)
    assert (tmp_path / "results.csv").exists()
    assert list((tmp_path / "evaluation").rglob("heatmaps.png"))
    # Completed pre-fix branches must migrate Quantus only, not classification/curves.
    cached_dir = tmp_path / "evaluation" / "fp32"
    saved = json.loads((cached_dir / "summary.json").read_text(encoding="utf-8"))
    saved.pop("quantus_protocol")
    (cached_dir / "summary.json").write_text(json.dumps(saved), encoding="utf-8")
    classification_before = (cached_dir / "classification.csv").read_bytes()
    per_image_before = (cached_dir / "per_image.json").read_bytes()
    migrated = exp.evaluate()
    assert (cached_dir / "classification.csv").read_bytes() == classification_before
    assert (cached_dir / "per_image.json").read_bytes() == per_image_before
    assert migrated[0]["classification_accuracy"] == results[0]["classification_accuracy"]
    assert "quantus_refresh_seconds" in migrated[0]
    results = migrated
    # Resume must not retrain, reprofile or change branch results.
    exp2 = Experiment(cfg)
    exp2.train()
    assert exp2.checkpoint_sha == exp.checkpoint_sha
    assert exp2.profile()["layers"] == profile["layers"]
    assert exp2.evaluate() == results
    sanity = exp2.sanity_check("fp32", n=1)
    assert len(sanity) == 3
    assert exp2.benchmark("uniform_w4a8", repeats=2, warmup=1)["batch"] == 1
    # Hot-resume and cold evaluation-only restore never call training/ILP again.
    import runpy
    resume = runpy.run_path(str(Path(__file__).resolve().parents[1] / "resume_evaluation.py"))["resume"]
    assert resume(exp2) == results
    assert resume(output_dir=tmp_path) == results
    assert (tmp_path / "evaluation_resume_patch.json").exists()


def test_manifest_prevents_test_calibration_leakage_and_config_change(monkeypatch, tmp_path):
    raw = fake_data()
    monkeypatch.setattr("xai_mpq.data.load_dataset", lambda *a, **k: raw)
    cfg = Config(dataset="beans", output_dir=str(tmp_path), device="cpu", workers=0,
                 calibration_size=6, profile_xai_size=3, test_xai_size=3, revision="synthetic-commit")
    datasets, manifest = prepare_data(cfg)
    assert manifest["partitions"]["calibration"]["source_split"] == "train"
    assert manifest["partitions"]["test_xai"]["source_split"] == "test"
    assert set(manifest["partitions"]["profile_xai"]["indices"]) <= set(manifest["partitions"]["calibration"]["indices"])
    cfg.calibration_size = 9
    with pytest.raises(ValueError, match="Manifest changed"):
        prepare_data(cfg)


def test_plantvillage_38_class_branch(monkeypatch, tmp_path):
    raw = fake_data(label="label", classes=38, counts=(380, 38, 76))
    # The real PlantVillage source exposes train/test only.
    del raw["validation"]
    monkeypatch.setattr("xai_mpq.data.load_dataset", lambda *a, **k: raw)
    cfg = Config(dataset="plantvillage", output_dir=str(tmp_path), device="cpu", workers=0,
                 calibration_size=76, profile_xai_size=38, test_xai_size=38, revision="synthetic-commit")
    ds, manifest = prepare_data(cfg)
    tr, va = (set(manifest["partitions"][s]["indices"]) for s in ("train", "validation"))
    assert len(manifest["class_names"]) == 38
    assert not tr & va and len(tr | va) == 380
    assert set(manifest["partitions"]["calibration"]["indices"]) <= tr


def test_generated_notebooks_have_valid_code_and_no_outputs():
    root = Path(__file__).resolve().parents[1]
    for path in root.glob("COLAB_*.ipynb"):
        import nbformat
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == "code":
                assert not cell.outputs
                source = "\n".join(line for line in cell.source.splitlines() if not line.startswith("%"))
                ast.parse(source)
