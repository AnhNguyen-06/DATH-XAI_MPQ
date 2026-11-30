from datasets import concatenate_datasets

from xai_mpq.config import Config
from xai_mpq.data import clean_development_partitions, prepare_data
from xai_mpq.utils import load_json

from test_pipeline import fake_data


def index_of(**splits):
    return {"splits": {name: [{"sha256": h, "dhash": "0"} for h in hashes]
                       for name, hashes in splits.items()}}


def test_exact_cleanup_priority_test_validation_train_and_stable_representative():
    index = index_of(test=["a", "test-only"], validation=["a", "b", "b", "val"],
                     train=["a", "b", "c", "c", "train"])
    parts = {name: (name, list(range(len(rows)))) for name, rows in index["splits"].items()}
    labels = {name: [0] * len(rows) for name, rows in index["splits"].items()}
    cleaned, report = clean_development_partitions(parts, index, labels)
    assert cleaned["test"][1] == [0, 1]
    assert cleaned["validation"][1] == [1, 3]
    assert cleaned["train"][1] == [2, 4]
    assert report["removed_count"] == 5 and report["test_preserved"]
    assert clean_development_partitions(parts, index, labels) == (cleaned, report)


def test_conflicting_labels_excluded_from_development_test_retained_and_reported():
    index = index_of(test=["shared", "shared"], train=["ambiguous", "ambiguous", "shared", "unique"])
    parts = {name: (name, list(range(len(rows)))) for name, rows in index["splits"].items()}
    labels = {"test": [1, 1], "train": [0, 1, 0, 0]}
    cleaned, report = clean_development_partitions(parts, index, labels)
    assert cleaned["test"][1] == [0, 1]
    assert cleaned["train"][1] == [3]
    assert report["conflicting_label_group_count"] == 2
    assert report["test_samples_in_conflicting_groups"] == ["test:0", "test:1"]
    assert len(report["within_test_duplicate_rows"]) == 1


def test_plantvillage_cleans_before_stratified_validation_and_resumes(monkeypatch, tmp_path):
    raw = fake_data(label="label", classes=38, counts=(380, 38, 76))
    del raw["validation"]
    # Source test contains copies of train's first two images.
    raw["test"] = concatenate_datasets([raw["test"], raw["train"].select([0, 1])])
    # Source train also contains duplicates, some of which match held-out test.
    raw["train"] = concatenate_datasets([raw["train"], raw["train"].select([0, 1, 2, 3])])
    monkeypatch.setattr("xai_mpq.data.load_dataset", lambda *a, **k: raw)
    cfg = Config(dataset="plantvillage", output_dir=str(tmp_path), revision="synthetic", device="cpu",
                 workers=0, calibration_size=76, profile_xai_size=38, test_xai_size=38)
    ds, manifest = prepare_data(cfg)
    parts = manifest["partitions"]
    assert len(ds["test"]) == 78
    assert len(ds["train"]) + len(ds["validation"]) == 378
    assert not {0, 1, 380, 381} & set(parts["train"]["indices"] + parts["validation"]["indices"])
    assert load_json(tmp_path / "duplicate_audit.json")["exact_cross_split_count"] == 0
    assert load_json(tmp_path / "deduplication_report.json")["removed_count"] == 6
    _, again = prepare_data(cfg)
    assert again == manifest


def test_beans_cleans_official_partitions_and_keeps_test(monkeypatch, tmp_path):
    raw = fake_data()
    raw["train"] = concatenate_datasets([raw["train"], raw["validation"].select([0])])
    raw["validation"] = concatenate_datasets([raw["validation"], raw["test"].select([0])])
    monkeypatch.setattr("xai_mpq.data.load_dataset", lambda *a, **k: raw)
    cfg = Config(dataset="beans", output_dir=str(tmp_path), revision="synthetic", device="cpu",
                 workers=0, calibration_size=6, profile_xai_size=3, test_xai_size=3)
    ds, manifest = prepare_data(cfg)
    assert len(ds["test"]) == 6
    assert len(ds["validation"]) == 6
    assert len(ds["train"]) == 18
    assert load_json(tmp_path / "duplicate_audit.json")["exact_cross_split_count"] == 0
    assert load_json(tmp_path / "deduplication_report.json")["removed_count"] == 2
