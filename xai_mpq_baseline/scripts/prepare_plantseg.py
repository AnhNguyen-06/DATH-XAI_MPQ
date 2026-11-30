"""Build manifest.csv for a PlantSeg class subset (lesion masks = localisation ROI).

PlantSeg release layout (verified 24/11/2026 on Zenodo 10.5281/zenodo.17719108, plantseg.zip):
  plantseg/images/{train,val,test}/<name>.jpg          5368 / 847 / 1562 images
  plantseg/annotations/{train,val,test}/<name>.png     single-channel L, pixel = disease class id, 0 = background
  plantseg/Metadata.csv  columns: Name, Index, Plant, Disease, Resolution, Label file, Mask ratio, URL, License, Split
Recommended: --label-source csv --metadata <plantseg>/Metadata.csv --name-col Name --label-col Disease
Labels: by default the dominant non-zero mask value of each image (``--label-source mask``),
or a metadata CSV (``--label-source csv --metadata M.csv --name-col Name --label-col Disease``).
Subset: ``--classes`` (ids or names, reproduce the Focused 10 classes) or ``--top-k`` most frequent.

  python scripts/prepare_plantseg.py --plantseg /content/data/plantseg --out /content/data/plantseg10 --top-k 10 \
      --label-source csv --metadata /content/data/plantseg/Metadata.csv --name-col Name --label-col Disease
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SPLITS = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dominant_class(mask_path):
    with Image.open(mask_path) as mask:
        a = np.asarray(mask)
    if a.ndim == 3:
        raise ValueError(f"{mask_path}: RGB mask; expected single-channel class-id PNG")
    values, counts = np.unique(a[(a > 0) & (a != 255)], return_counts=True)
    return int(values[np.argmax(counts)]) if len(values) else None


def write_manifest(out, rows, audit):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "preparation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def prepare_focused(root, out, manifest_path):
    reference = manifest_path.read_bytes()
    manifest = json.loads(reference)
    if hashlib.sha256((root / "Metadata.csv").read_bytes()).hexdigest() != manifest["metadata_sha256"]:
        raise ValueError("PlantSeg metadata differs from the Focused cohort")
    counts, rows = Counter(), []
    for r in manifest["records"]:
        image, mask = root / r["image"], root / r["mask"]
        with Image.open(image) as im, Image.open(mask) as mk:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            pixels = np.asarray(mk)
            if rgb.size != mk.size or pixels.ndim != 2 or not np.any(pixels == r["mask_id"]):
                raise ValueError(f"Invalid Focused image/mask pair: {r['sample_id']}")
            image_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if image_hash != r["sha256"] or hashlib.sha256(mask.read_bytes()).hexdigest() != r["mask_sha256"]:
            raise ValueError(f"PlantSeg image or mask differs from Focused: {r['sample_id']}")
        rows.append({"image_path": os.path.relpath(image, out), "label": r["label"],
                     "class_name": r["disease"], "split": r["split"],
                     "mask_path": os.path.relpath(mask, out), "mask_id": r["mask_id"]})
        counts[r["split"]] += 1
    write_manifest(out, rows, {"focused_manifest_sha256": hashlib.sha256(reference).hexdigest(),
                               "archive_md5": manifest["archive_md5"], "split_counts": dict(counts),
                               "mask_policy": "class id only, 255 ignored"})
    print(f"Verified {len(rows)} Focused rows (train/validation/test): {dict(counts)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plantseg", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--images-dir", default="images")
    p.add_argument("--masks-dir", default="annotations")
    p.add_argument("--label-source", choices=["mask", "csv"], default="mask")
    p.add_argument("--metadata", type=Path)
    p.add_argument("--name-col", default="Name")
    p.add_argument("--label-col", default="Disease")
    p.add_argument("--class-names", type=Path, help="text file, line k = name of mask id k (optional)")
    p.add_argument("--classes", nargs="+", help="class ids or names to keep (overrides --top-k)")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--min-per-split", type=int, default=5)
    p.add_argument("--focused-manifest", type=Path, help="reuse the frozen PlantSeg Focused cohort")
    args = p.parse_args(argv)
    root = args.plantseg.resolve()
    if args.focused_manifest:
        prepare_focused(root, args.out, args.focused_manifest)
        return
    id_names = {}
    if args.class_names:
        id_names = {i: n.strip() for i, n in enumerate(args.class_names.read_text().splitlines()) if n.strip()}
    meta = {}
    if args.label_source == "csv":
        with args.metadata.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                meta[Path(r[args.name_col]).stem] = (r[args.label_col].strip(), int(r["Index"]) + 1)
    rows, missing = [], Counter()
    for split_dir in sorted((root / args.images_dir).iterdir()):
        split = SPLITS.get(split_dir.name.lower())
        if split is None or not split_dir.is_dir():
            continue
        for image in sorted(split_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXT:
                continue
            mask = root / args.masks_dir / split_dir.name / (image.stem + ".png")
            if not mask.exists():
                missing["mask"] += 1
                continue
            with Image.open(image) as im, Image.open(mask) as mk:
                if ImageOps.exif_transpose(im).size != mk.size:
                    missing["size_mismatch"] += 1
                    continue
            if args.label_source == "mask":
                cid = dominant_class(mask)
                if cid is None:
                    missing["empty_mask"] += 1
                    continue
                key = id_names.get(cid, str(cid))
            else:
                match = meta.get(image.stem)
                if match is None:
                    missing["metadata"] += 1
                    continue
                key, cid = match
            rows.append({"image": image, "mask": mask, "split": split, "key": key, "mask_id": cid})
    if not rows:
        raise SystemExit(f"No image/mask pairs under {root}; check --images-dir/--masks-dir layout")
    counts = Counter(r["key"] for r in rows if r["split"] == "train")
    if len(counts) < max(2, args.top_k if not args.classes else 2):
        raise SystemExit(f"Only {len(counts)} distinct labels found ({list(counts)[:5]}). Masks are probably "
                         "binary, not class ids: use --label-source csv with the official metadata.")
    if missing["size_mismatch"] > 0.05 * (len(rows) + missing["size_mismatch"]):
        raise SystemExit(f"{missing['size_mismatch']} image/mask size mismatches (>5%); check layout/EXIF")
    if args.classes:
        keep = [c for c in args.classes]
        unknown = set(keep) - set(counts)
        if unknown:
            raise SystemExit(f"Unknown classes {sorted(unknown)}; available e.g. {list(counts)[:10]}")
    else:
        keep = [k for k, _ in counts.most_common(args.top_k)]
    for k in keep:
        for s in ("train", "test"):
            n = sum(r["key"] == k and r["split"] == s for r in rows)
            if n < args.min_per_split:
                raise SystemExit(f"Class {k} has {n} {s} images (< {args.min_per_split})")
    keep = sorted(keep)
    label_of = {k: i for i, k in enumerate(keep)}
    args.out.mkdir(parents=True, exist_ok=True)
    out_rows = [{"image_path": os.path.relpath(r["image"], args.out), "label": label_of[r["key"]],
                 "class_name": r["key"], "split": r["split"],
                 "mask_path": os.path.relpath(r["mask"], args.out), "mask_id": r["mask_id"]}
                for r in rows if r["key"] in label_of]
    write_manifest(args.out, out_rows, {"skipped": dict(missing), "classes": keep,
                                      "mask_policy": "class id only, 255 ignored"})
    table = Counter((r["class_name"], r["split"]) for r in out_rows)
    print(f"Wrote {len(out_rows)} rows, {len(keep)} classes -> {args.out / 'manifest.csv'}")
    print(f"Skipped: {dict(missing)}")
    for k in keep:
        print(f"  {label_of[k]:2d} {k}: " + ", ".join(f"{s}={table[(k, s)]}" for s in ("train", "validation", "test")))


if __name__ == "__main__":
    main()
