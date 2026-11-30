"""Immutable HF revisions, explicit manifests, train-only calibration, duplicate audit."""
import hashlib
from collections import Counter, defaultdict

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .utils import fingerprint, load_json, save_json

SOURCES = {"plantvillage": ("GVJahnavi/PlantVillage_dataset", "label", 38),
           "beans": ("AI-Lab-Makerere/beans", "labels", 3)}
LOCAL_DATASETS = {"plantseg"}  # manifest.csv under cfg.data_root


def stratified_indices(labels, n, seed):
    """Balanced round-robin draw, exact n, no replacement; capped at population."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, y in enumerate(labels):
        groups[int(y)].append(i)
    queues = [rng.permutation(v).tolist() for _, v in sorted(groups.items())]
    result = []
    while len(result) < min(n, len(labels)):
        for q in queues:
            if q and len(result) < min(n, len(labels)):
                result.append(q.pop())
    rng.shuffle(result)
    return result


def split_validation(labels, fraction, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, y in enumerate(labels):
        groups[int(y)].append(i)
    train, val = [], []
    for ids in groups.values():
        ids = rng.permutation(ids).tolist()
        k = max(1, round(len(ids) * fraction))
        if k >= len(ids):
            raise ValueError("A class has too few samples for an independent validation split")
        val.extend(ids[:k])
        train.extend(ids[k:])
    return sorted(train), sorted(val)


def transforms(image_size, train=False):
    ops = ([T.RandomResizedCrop(image_size, scale=(.8, 1.)), T.RandomHorizontalFlip(),
            T.RandomRotation(15), T.ColorJitter(.1, .1, .1)] if train else
           [T.Resize(round(image_size * 256 / 224)), T.CenterCrop(image_size)])
    return T.Compose(ops + [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])


class HFSamples(Dataset):
    def __init__(self, split, indices, label_key, transform, split_name):
        self.split, self.indices, self.label_key = split, list(indices), label_key
        self.transform, self.split_name = transform, split_name

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        row = self.split[int(i)]
        image = row["image"]
        if not isinstance(image, Image.Image):
            raise TypeError("Expected decoded Hugging Face PIL image")
        return self.transform(image.convert("RGB")), int(row[self.label_key]), f"{self.split_name}:{i}"


def image_index(raw, label_key, out, identity):
    """Cache decoded-image hashes once per immutable source/snapshot."""
    signature = fingerprint({"identity": identity, "label_key": label_key,
                             "splits": {k: [v._fingerprint, len(v)] for k, v in raw.items()}})
    path = out / "image_content_index.json"
    if path.exists():
        cached = load_json(path)
        if cached["signature"] == signature:
            return cached
    result = {"signature": signature, "splits": {}}
    for source in ("train", "validation", "test"):
        if source not in raw:
            continue
        entries = []
        for i in range(len(raw[source])):
            im = raw[source][i]["image"].convert("RGB")
            digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            a = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
            dhash = np.packbits((a[:, 1:] > a[:, :-1]).reshape(-1)).tobytes().hex()
            entries.append({"sha256": digest, "dhash": dhash})
            if (i + 1) % 5000 == 0:
                print(f"Image audit {source}: {i + 1}/{len(raw[source])}", flush=True)
        result["splits"][source] = entries
    save_json(path, result)
    return result


def clean_development_partitions(partitions, index, labels):
    """Keep test intact; remove duplicate/ambiguous development samples.

    Deterministic priority: test > official validation > train; lowest source
    index wins within a development split. PlantVillage validation is made only
    AFTER cleaning the source train. Conflicting-label hashes are excluded from
    development; original test labels/rows remain unchanged and are reported.
    """
    label_sets = defaultdict(set)
    for source, ids in partitions.values():
        for i in ids:
            label_sets[index["splits"][source][i]["sha256"]].add(int(labels[source][i]))
    conflicts = {h for h, values in label_sets.items() if len(values) > 1}
    seen, cleaned, removed = {}, {}, []
    test_duplicate_rows, test_conflict_ids = [], []
    for part in ("test", "validation", "train"):
        if part not in partitions:
            continue
        source, ids = partitions[part]
        kept = []
        for i in sorted(ids):
            digest = index["splits"][source][i]["sha256"]
            sid = f"{source}:{i}"
            anchor = seen.get(digest)
            if part == "test":
                kept.append(i)
                if anchor:
                    test_duplicate_rows.append({"sample_id": sid, "same_as": anchor[1]})
                if digest in conflicts:
                    test_conflict_ids.append(sid)
                seen.setdefault(digest, (part, sid))
                continue
            reason = ("conflicting_labels" if digest in conflicts else
                      ("cross_split_duplicate" if anchor and anchor[0] != part else
                       "within_split_duplicate" if anchor else None))
            if reason:
                removed.append({"partition": part, "sample_id": sid, "reason": reason,
                                "retained_reference": anchor[1] if anchor else None,
                                "sha256": digest})
            else:
                kept.append(i)
                seen[digest] = (part, sid)
        cleaned[part] = (source, kept)
    report = {"policy": "exact_rgb_v2_test_fixed_deduplicate_development_before_validation",
              "test_preserved": True, "removed_count": len(removed), "removed_samples": removed,
              "removed_by_reason": dict(Counter(r["reason"] for r in removed)),
              "conflicting_label_group_count": len(conflicts),
              "test_samples_in_conflicting_groups": test_conflict_ids,
              "within_test_duplicate_rows": test_duplicate_rows,
              "limitation": "Exact RGB only; near duplicates/subject groups not resolved; source test retained"}
    return cleaned, report


def duplicate_audit(raw, partitions, out, index=None):
    """Exact decoded RGB + 64-bit dHash screen. Near matches need human review."""
    exact = {}
    exact_cross, dhashes = [], {}
    for part, (source, indices) in partitions.items():
        dhashes[part] = []
        for i in indices:
            if index is None:
                im = raw[source][int(i)]["image"].convert("RGB")
                key = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                a = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
                dhash = np.packbits((a[:, 1:] > a[:, :-1]).reshape(-1)).tobytes().hex()
            else:
                entry = index["splits"][source][i]
                key, dhash = entry["sha256"], entry["dhash"]
            sid = f"{source}:{i}"
            if key in exact and exact[key][0] != part:
                exact_cross.append([exact[key][1], sid])
            else:
                exact[key] = (part, sid)
            dhashes[part].append([sid, dhash])
    save_json(out / "duplicate_audit.json", {
        "exact_cross_split_count": len(exact_cross), "exact_cross_split_pairs": exact_cross,
        "near_duplicate_status": "dHash values exported; no claim of subject/group independence",
    })
    save_json(out / "image_dhashes.json", dhashes)
    if exact_cross:
        raise ValueError("Exact image leakage across splits; inspect duplicate_audit.json before proceeding")


def prepare_data(cfg):
    if cfg.dataset in LOCAL_DATASETS:
        from .local_data import prepare_local
        return prepare_local(cfg)
    source, key, expected = SOURCES[cfg.dataset]
    cfg.root.mkdir(parents=True, exist_ok=True)
    path = cfg.root / "data_manifest.json"
    previous = load_json(path) if path.exists() else None
    revision = (previous["revision"] if previous else
                cfg.revision or HfApi().dataset_info(source).sha)
    if previous and (previous["source"] != source or previous["seed"] != cfg.seed or
                     (cfg.revision and cfg.revision != revision)):
        raise ValueError("Data configuration changed: choose a fresh output_dir")
    raw = load_dataset(source, revision=revision)
    label_columns = {name: list(split[key]) for name, split in raw.items()}
    names = raw["train"].features[key].names
    if len(names) != expected:
        raise ValueError(f"Expected {expected} classes, got {len(names)}")
    for split in raw.values():
        if split.features[key].names != names:
            raise ValueError("Class mapping differs between source splits")
    source_parts = ("train", "test") if cfg.dataset == "plantvillage" else ("train", "validation", "test")
    parts = {s: (s, list(range(len(raw[s])))) for s in source_parts}
    cleanup = {"policy": "disabled", "removed_count": 0}
    index = None
    if cfg.audit_duplicates:
        index = image_index(raw, key, cfg.root, {"source": source, "revision": revision})
        parts, cleanup = clean_development_partitions(parts, index, label_columns)
        save_json(cfg.root / "deduplication_report.json", cleanup)
        print(f"Exact-image cleanup: removed {cleanup['removed_count']} development rows; test unchanged", flush=True)
        if cleanup["test_samples_in_conflicting_groups"] or cleanup["within_test_duplicate_rows"]:
            print("Source test has duplicate/conflicting-label groups; details recorded in deduplication_report.json", flush=True)
    if cfg.dataset == "plantvillage":
        retained = parts["train"][1]
        tr, va = split_validation([label_columns["train"][i] for i in retained], .1, cfg.seed)
        parts["train"] = ("train", sorted(retained[i] for i in tr))
        parts["validation"] = ("train", sorted(retained[i] for i in va))
    for part in ("train", "validation"):
        s, ids = parts[part]
        if {label_columns[s][i] for i in ids} != set(range(expected)):
            raise ValueError(f"Missing classes in {part} after cleanup; inspect deduplication_report.json")
    labels = [label_columns["train"][i] for i in parts["train"][1]]
    cal_local = stratified_indices(labels, cfg.calibration_size, cfg.seed)
    if len(cal_local) != cfg.calibration_size:
        raise ValueError("Not enough train samples for requested calibration size")
    parts["calibration"] = ("train", [parts["train"][1][i] for i in cal_local])
    # Keep XAI profiling in train calibration; no test-driven bit allocation.
    cal_labels = [label_columns["train"][i] for i in parts["calibration"][1]]
    pids = stratified_indices(cal_labels, cfg.profile_xai_size, cfg.seed + 1)
    parts["profile_xai"] = ("train", [parts["calibration"][1][i] for i in pids])
    test_labels = label_columns["test"]
    parts["test_xai"] = ("test", stratified_indices(test_labels, cfg.test_xai_size, cfg.seed + 2))
    manifest = {"source": source, "revision": revision, "seed": cfg.seed, "class_names": names,
                "fingerprints": {k: s._fingerprint for k, s in raw.items()},
                "partitions": {k: {"source_split": v[0], "indices": v[1]} for k, v in parts.items()},
                "class_counts": {k: dict(Counter(str(label_columns[s][i]) for i in ids))
                                 for k, (s, ids) in parts.items()},
                "sampling": "balanced-without-replacement calibration/XAI; stratified validation",
                "deduplication": {k: v for k, v in cleanup.items() if k != "removed_samples"}}
    if previous and fingerprint(previous) != fingerprint(manifest):
        raise ValueError("Manifest changed; use a new output directory")
    if cfg.audit_duplicates:
        # Verify cleaned partitions, replacing any pre-cleaning failure report.
        duplicate_audit(raw, {k: parts[k] for k in ("train", "validation", "test")}, cfg.root, index)
    save_json(path, manifest)
    datasets = {k: HFSamples(raw[s], ids, key, transforms(cfg.image_size, k == "train"), s)
                for k, (s, ids) in parts.items()}
    return datasets, manifest


def loader(dataset, batch, cfg, shuffle=False):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=cfg.workers,
                      pin_memory=cfg.device.startswith("cuda"),
                      generator=torch.Generator().manual_seed(cfg.seed))
