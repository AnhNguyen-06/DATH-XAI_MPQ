"""Local folder dataset (PlantSeg subset) described by one manifest.csv.

manifest.csv columns (header required, paths relative to data_root):
  image_path   relative path of the RGB image
  label        integer class id, 0..C-1
  class_name   human-readable class name (must be consistent per label)
  split        train | validation | test   (validation optional: carved from train)
  mask_path    optional relative path of a binary lesion mask PNG (non-zero = ROI)
  mask_id      optional PlantSeg class id (255 = ignored when set)

The manifest is produced by scripts/prepare_plantseg.py.
Policies mirror data.py: test kept intact, exact-RGB duplicates removed from
development splits, explicit partitions saved to data_manifest.json.
"""
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .data import clean_development_partitions, split_validation, stratified_indices, transforms
from .utils import fingerprint, load_json, save_json

REQUIRED = ("image_path", "label", "class_name", "split")


def read_manifest(root):
    root = Path(root)
    path = root / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/prepare_<dataset>.py first")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(c not in rows[0] for c in REQUIRED):
        raise ValueError(f"manifest.csv needs columns {REQUIRED}")
    names = {}
    for r in rows:
        r["label"] = int(r["label"])
        if r["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"Bad split {r['split']!r} for {r['image_path']}")
        if names.setdefault(r["label"], r["class_name"]) != r["class_name"]:
            raise ValueError(f"Label {r['label']} maps to two class names")
        r["mask_path"] = (r.get("mask_path") or "").strip() or None
        r["mask_id"] = int(r["mask_id"]) if r.get("mask_id") else None
        if not (root / r["image_path"]).exists():
            raise FileNotFoundError(root / r["image_path"])
        if r["mask_path"] and not (root / r["mask_path"]).exists():
            raise FileNotFoundError(root / r["mask_path"])
    if sorted(names) != list(range(len(names))):
        raise ValueError("Labels must be contiguous 0..C-1")
    return rows, [names[i] for i in range(len(names))], sha256_bytes(path.read_bytes())


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def mask_pixels(mask, image_size):
    """Same geometry as the eval image transform: resize shorter side, centre crop."""
    mask = TF.resize(mask, round(image_size * 256 / 224), interpolation=TF.InterpolationMode.NEAREST)
    mask = TF.center_crop(mask, image_size)
    return np.asarray(mask)


def mask_transform(mask, image_size):
    return torch.from_numpy(mask_pixels(mask, image_size) > 0)


class LocalSamples(Dataset):
    def __init__(self, root, rows, indices, transform, image_size, split_name):
        self.root, self.rows, self.indices = Path(root), rows, list(indices)
        self.transform, self.image_size, self.split_name = transform, image_size, split_name

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        r = self.rows[i]
        with Image.open(self.root / r["image_path"]) as im:
            x = self.transform(ImageOps.exif_transpose(im).convert("RGB"))
        return x, r["label"], f"row:{i}"

    def has_masks(self):
        return all(self.rows[i]["mask_path"] for i in self.indices)

    def mask(self, index):
        """Boolean HxW ROI aligned with the eval transform, or None."""
        masks = self.mask_and_valid(index)
        return torch.from_numpy(masks[0]) if masks is not None else None

    def mask_and_valid(self, index):
        r = self.rows[self.indices[index]]
        if not r["mask_path"]:
            return None
        with Image.open(self.root / r["mask_path"]) as m:
            pixels = mask_pixels(m.copy() if r.get("mask_id") is not None else m.convert("L"), self.image_size)
            if r.get("mask_id") is None:
                return pixels > 0, None
            return pixels == r["mask_id"], pixels != 255


def content_index(root, rows, out):
    """Decoded-RGB sha256 + dHash per manifest row, cached by manifest hash."""
    signature = fingerprint({"exif_transpose": True, "rows": rows})
    path = out / "image_content_index.json"
    if path.exists():
        cached = load_json(path)
        if cached["signature"] == signature:
            return cached
    entries = []
    for n, r in enumerate(rows):
        with Image.open(Path(root) / r["image_path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            a = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
        entries.append({"sha256": digest,
                        "dhash": np.packbits((a[:, 1:] > a[:, :-1]).reshape(-1)).tobytes().hex()})
        if (n + 1) % 2000 == 0:
            print(f"Image audit: {n + 1}/{len(rows)}", flush=True)
    result = {"signature": signature, "splits": {"all": entries}}
    save_json(path, result)
    return result


def prepare_local(cfg):
    root = Path(cfg.data_root)
    cfg.root.mkdir(parents=True, exist_ok=True)
    rows, names, manifest_sha = read_manifest(root)
    labels = {"all": [r["label"] for r in rows]}
    parts = {s: ("all", [i for i, r in enumerate(rows) if r["split"] == s])
             for s in ("train", "validation", "test")}
    if not parts["test"][1] or not parts["train"][1]:
        raise ValueError("manifest.csv needs train and test rows")
    cleanup = {"policy": "disabled", "removed_count": 0}
    if cfg.audit_duplicates:
        index = content_index(root, rows, cfg.root)
        present = {k: v for k, v in parts.items() if v[1]}
        cleaned, cleanup = clean_development_partitions(present, index, labels)
        parts.update(cleaned)
        save_json(cfg.root / "deduplication_report.json", cleanup)
        print(f"Exact-image cleanup: removed {cleanup['removed_count']} development rows; test unchanged",
              flush=True)
    if not parts["validation"][1]:
        retained = parts["train"][1]
        tr, va = split_validation([rows[i]["label"] for i in retained], .1, cfg.seed)
        parts["train"] = ("all", sorted(retained[i] for i in tr))
        parts["validation"] = ("all", sorted(retained[i] for i in va))
    expected = set(range(len(names)))
    for part in ("train", "validation", "test"):
        got = {rows[i]["label"] for i in parts[part][1]}
        if got != expected:
            raise ValueError(f"{part} misses classes {sorted(expected - got)}")
    train_ids = parts["train"][1]
    cal_local = stratified_indices([rows[i]["label"] for i in train_ids], cfg.calibration_size, cfg.seed)
    if len(cal_local) != cfg.calibration_size:
        raise ValueError("Not enough train samples for requested calibration size")
    parts["calibration"] = ("all", [train_ids[i] for i in cal_local])
    cal_ids = parts["calibration"][1]
    pids = stratified_indices([rows[i]["label"] for i in cal_ids], cfg.profile_xai_size, cfg.seed + 1)
    parts["profile_xai"] = ("all", [cal_ids[i] for i in pids])
    val_ids = parts["validation"][1]
    vids = stratified_indices([rows[i]["label"] for i in val_ids], cfg.validation_xai_size, cfg.seed + 3)
    parts["validation_xai"] = ("all", [val_ids[i] for i in vids])
    test_ids = parts["test"][1]
    tids = stratified_indices([rows[i]["label"] for i in test_ids], cfg.test_xai_size, cfg.seed + 2)
    parts["test_xai"] = ("all", [test_ids[i] for i in tids])
    overlap = set(parts["train"][1]) & set(test_ids) or set(val_ids) & set(test_ids)
    if overlap:
        raise ValueError("Row-level overlap between development and test partitions")
    manifest = {"source": f"local:{cfg.dataset}", "manifest_sha256": manifest_sha, "seed": cfg.seed,
                "revision": manifest_sha, "class_names": names,
                "partitions": {k: {"source_split": v[0], "indices": v[1]} for k, v in parts.items()},
                "class_counts": {k: dict(Counter(str(rows[i]["label"]) for i in ids))
                                 for k, (_, ids) in parts.items()},
                "mask_coverage": {k: float(np.mean([bool(rows[i]["mask_path"]) for i in ids]))
                                  for k, (_, ids) in parts.items()},
                "sampling": "balanced-without-replacement calibration/XAI; stratified validation",
                "deduplication": {k: v for k, v in cleanup.items() if k != "removed_samples"}}
    audit = root / "preparation_audit.json"
    if audit.exists():
        manifest["preparation_audit_sha256"] = sha256_bytes(audit.read_bytes())
    path = cfg.root / "data_manifest.json"
    if path.exists() and fingerprint(load_json(path)) != fingerprint(manifest):
        raise ValueError("Manifest changed; use a new output directory")
    save_json(path, manifest)
    datasets = {k: LocalSamples(root, rows, ids, transforms(cfg.image_size, k == "train"), cfg.image_size, k)
                for k, (_, ids) in parts.items()}
    return datasets, manifest
