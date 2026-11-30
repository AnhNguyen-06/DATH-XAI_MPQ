"""Staged Colab workflow; no test samples used by training/profiling/allocation."""
import copy
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

from .allocation import make_plans
from .data import loader, prepare_data, stratified_indices
from .explanations import (choose_cam_layer, compare_maps, gradcam, perturbation_curves,
                           quantus_metrics, randomisation_test)
from .profiling import collect_maps, predictions, profile
from .quantization import (calibrate, enable_hessian, estimated_bytes, make_quantized,
                            quantizable_layers, storage_spec)
from .utils import (environment, fingerprint, load_json, mean_ci, save_json,
                    seed_all, sha256_file, write_csv)

QUANTUS_PROTOCOL = "per_image_seeded_degenerate_guard_v2"


class Experiment:
    def __init__(self, cfg):
        self.cfg = cfg
        if cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Select a GPU Colab runtime, or explicitly set cfg.device='cpu'")
        seed_all(cfg.seed)
        cfg.root.mkdir(parents=True, exist_ok=True)
        runfile = cfg.root / "config.json"
        if runfile.exists() and fingerprint(load_json(runfile)) != fingerprint(cfg.to_dict()):
            raise ValueError("Configuration changed: choose a new output_dir")
        save_json(runfile, cfg.to_dict())
        source_hashes = {p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")}
        codepath = cfg.root / "source_manifest.json"
        if codepath.exists() and load_json(codepath) != source_hashes:
            raise ValueError("Source changed: use a new output_dir to avoid reusing stale results")
        save_json(codepath, source_hashes)
        if not (cfg.root / "environment.json").exists():
            save_json(cfg.root / "environment.json", environment())
        save_json(cfg.root / "environment_latest.json", environment())
        self.datasets, self.manifest = prepare_data(cfg)
        self.model = None

    def train(self):
        cfg = self.cfg
        path = cfg.root / "fp32_best.pt"
        model = timm.create_model(cfg.model_name, pretrained=cfg.pretrained and not path.exists(),
                                  num_classes=len(self.manifest["class_names"]))
        model = enable_hessian(model).to(cfg.device)
        expected = {"manifest_hash": fingerprint(self.manifest), "model": cfg.model_name,
                    "classes": self.manifest["class_names"], "image_size": cfg.image_size}
        complete = cfg.root / "training_complete.json"
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
        start, best, history = 0, -1., []
        last = cfg.root / "fp32_last.pt"
        train_loader = loader(self.datasets["train"], cfg.train_batch, cfg, shuffle=True)
        if last.exists() and not complete.exists():
            state = torch.load(last, map_location=cfg.device, weights_only=False)
            if state["metadata"] != expected:
                raise ValueError("Checkpoint metadata mismatch")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start, best, history = state["epoch"] + 1, state["best"], state["history"]
            torch.set_rng_state(state["rng_torch"].cpu())
            random.setstate(state["rng_python"])
            np.random.set_state(state["rng_numpy"])
            train_loader.generator.set_state(state["rng_loader"].cpu())
            if torch.cuda.is_available() and state["rng_cuda"] is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
        if not complete.exists():
            for epoch in range(start, cfg.epochs):
                model.train()
                total, correct, loss_total = 0, 0, 0.
                for x, y, _ in train_loader:
                    x, y = x.to(cfg.device), y.to(cfg.device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()
                    total += len(y)
                    correct += int((logits.argmax(1) == y).sum())
                    loss_total += float(loss.detach()) * len(y)
                model.eval()
                logits, y, _ = predictions(model, loader(self.datasets["validation"], cfg.eval_batch, cfg), cfg.device)
                val_acc = float((logits.argmax(1) == y).float().mean())
                history.append({"epoch": epoch + 1, "train_loss": loss_total / total,
                                "train_acc": correct / total, "val_acc": val_acc})
                if val_acc > best:
                    best = val_acc
                    best_tmp = path.with_suffix(".pt.tmp")
                    torch.save({"model": model.state_dict(), "metadata": expected, "epoch": epoch,
                                "val_acc": val_acc}, best_tmp)
                    best_tmp.replace(path)
                scheduler.step()
                state = {"model": model.state_dict(), "metadata": expected,
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                         "epoch": epoch, "best": best, "history": history,
                         "rng_torch": torch.get_rng_state(), "rng_python": random.getstate(),
                         "rng_numpy": np.random.get_state(), "rng_loader": train_loader.generator.get_state(),
                         "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
                tmp = last.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(last)
                write_csv(cfg.root / "training_history.csv", history)
                print(history[-1], flush=True)
            save_json(complete, {"epochs": cfg.epochs, "best_val_acc": best})
        state = torch.load(path, map_location=cfg.device, weights_only=False)
        if state["metadata"] != expected:
            raise ValueError("FP32 checkpoint metadata mismatch")
        model.load_state_dict(state["model"])
        self.model = model.eval()
        self.checkpoint_sha = sha256_file(path)
        self.cam_layer, shape = choose_cam_layer(model, cfg.image_size, cfg.device)
        self.spec = storage_spec(model)
        save_json(cfg.root / "model_inventory.json", {"checkpoint_sha256": self.checkpoint_sha,
                  "cam_layer": self.cam_layer, "cam_shape": shape, "storage": self.spec,
                  "fp32_state_bytes": sum(t.numel() * t.element_size() for t in model.state_dict().values()),
                  "quantization_scope": "Conv/Linear W + affine input A8; remaining ops FP32; identity STE"})
        return self.model

    def calibrate(self):
        self._require_model()
        path = self.cfg.root / "activation_calibration.json"
        signature = fingerprint({"checkpoint": self.checkpoint_sha, "manifest": self.manifest,
                                 "batch": self.cfg.calibration_batch})
        if path.exists():
            result = load_json(path)
            if result["signature"] != signature:
                raise ValueError("Calibration provenance mismatch")
            self.scales = result["scales"]
        else:
            self.scales = calibrate(self.model, loader(self.datasets["calibration"],
                                    self.cfg.calibration_batch, self.cfg), self.cfg.device)
            save_json(path, {"signature": signature, "scales": self.scales,
                             "method": "affine per-tensor input min/max; FP32 graph; fixed shared ranges"})
        return self.scales

    def profile(self, batch=None):
        self.calibrate()
        return profile(self.model, self.datasets, self.scales, self.cam_layer, self.cfg,
                       self.checkpoint_sha, batch)

    def allocate(self, profile_result=None):
        profile_result = profile_result or self.profile()
        self.plans = make_plans(profile_result, self.spec, self.cfg)
        save_json(self.cfg.root / "bit_plans.json", self.plans)
        rows = [{"method": method, "layer": layer, "weight_bits": bit, "activation_bits": 8}
                for method, entry in self.plans.items() if entry.get("plan")
                for layer, bit in entry["plan"].items()]
        write_csv(self.cfg.root / "bit_plans.csv", rows)
        return self.plans

    def _require_model(self):
        if self.model is None:
            raise RuntimeError("Run experiment.train() first to load/create fixed FP32 checkpoint")

    def model_for(self, name):
        if not hasattr(self, "plans"):
            self.plans = load_json(self.cfg.root / "bit_plans.json")
        entry = self.plans[name]
        if entry["status"] == "infeasible":
            raise ValueError(f"Infeasible budget: {name}")
        return (copy.deepcopy(self.model) if entry["plan"] is None else
                make_quantized(self.model, entry["plan"], self.scales)).to(self.cfg.device).eval()

    def validate_and_freeze(self, budget_ratio=.65, all_budgets=False):
        """Record validation results; choose comparison set by PREDECLARED budget.

        No implicit best-test selection. Native LAMP-Q remains a separate-budget
        anchor; only *_budget* branches are matched-budget comparisons.
        """
        self.calibrate()
        if not hasattr(self, "plans"):
            self.plans = load_json(self.cfg.root / "bit_plans.json")
        val = []
        for name, entry in self.plans.items():
            if entry["status"] == "infeasible":
                continue
            model = self.model_for(name)
            logits, y, _ = predictions(model, loader(self.datasets["validation"], self.cfg.eval_batch, self.cfg), self.cfg.device)
            val.append({"method": name, "validation_accuracy": float((logits.argmax(1) == y).float().mean()),
                        "estimated_bytes": entry.get("estimated_bytes")})
            del model
        write_csv(self.cfg.root / "validation_results.csv", val)
        names = [name for name, entry in self.plans.items() if entry["status"] != "infeasible" and
                 ("_budget" not in name or all_budgets or name.endswith(f"budget{budget_ratio:.2f}"))]
        if not any(name.startswith("xai_aware_budget") for name in names):
            raise ValueError("Requested budget not present/feasible; inspect bit_plans.json")
        frozen = {"checkpoint_sha256": self.checkpoint_sha, "plan_hash": fingerprint(self.plans),
                  "methods": names, "predeclared_budget_ratio": budget_ratio,
                  "test_xai_ids": self.manifest["partitions"]["test_xai"],
                  "policy": "comparison methods fixed before opening test outcomes"}
        path = self.cfg.root / "frozen_evaluation.json"
        if path.exists() and fingerprint(load_json(path)) != fingerprint(frozen):
            raise ValueError("Evaluation already frozen differently; use a new output directory")
        save_json(path, frozen)
        return frozen

    def evaluate(self):
        self.calibrate()
        frozen = load_json(self.cfg.root / "frozen_evaluation.json")
        if not hasattr(self, "plans"):
            self.plans = load_json(self.cfg.root / "bit_plans.json")
        if frozen["plan_hash"] != fingerprint(self.plans) or frozen["checkpoint_sha256"] != self.checkpoint_sha:
            raise ValueError("Frozen evaluation provenance mismatch")
        cfg, testx = self.cfg, self.datasets["test_xai"]
        ref_maps, ref_valid, targets, ids = collect_maps(self.model, testx, self.cam_layer, cfg)
        summary = []
        for name in frozen["methods"]:
            destination = cfg.root / "evaluation" / name
            destination.mkdir(parents=True, exist_ok=True)
            if (destination / "summary.json").exists():
                saved = load_json(destination / "summary.json")
                if saved.get("quantus_protocol") != QUANTUS_PROTOCOL:
                    # Migrate only cheap Quantus subset, never repeat completed
                    # classification, 512-image CAM drift or perturbation curves.
                    saved = self._refresh_quantus(name, destination, saved, testx, targets)
                summary.append(saved)
                continue
            started = time.perf_counter()
            model = self.model_for(name)
            logits, y, testids = predictions(model, loader(self.datasets["test"], cfg.eval_batch, cfg), cfg.device)
            pred = logits.argmax(1)
            cm = torch.bincount(y * logits.shape[1] + pred,
                                minlength=logits.shape[1] ** 2).reshape(logits.shape[1], -1).double()
            f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
            write_csv(destination / "classification.csv", [{"sample_id": sid, "label": int(label),
                "prediction": int(p), "correct": bool(p == label)} for sid, label, p in zip(testids, y, pred)])
            per_image, q_images, q_targets, q_maps = [], [], [], []
            gallery = []
            for i in range(len(testx)):
                x, label, sid = testx[i]
                image = x[None].to(cfg.device)
                cam, valid, scores = gradcam(model, image, [targets[i]], self.cam_layer)
                comparison = compare_maps(ref_maps[i].numpy(), cam[0].cpu().numpy(), cfg.topk)
                row = {"sample_id": sid, "label": label, "target": targets[i],
                       "prediction": int(scores.argmax(1)), "reference_valid": ref_valid[i],
                       "candidate_valid": bool(valid[0]), "both_correct": targets[i] == label and int(scores.argmax(1)) == label,
                       **comparison}
                # Faithfulness excluded for constant maps; don't use an arbitrary tie order as evidence.
                row.update(perturbation_curves(model, image, targets[i], cam[0], cfg.curve_steps)
                           if valid[0] else {"deletion_auc": None, "insertion_auc": None})
                if i < cfg.quantus_size and valid[0]:
                    q_images.append(x)
                    q_targets.append(targets[i])
                    q_maps.append(cam[0].cpu())
                for fraction in (.10, .20):
                    c = compare_maps(ref_maps[i].numpy(), cam[0].cpu().numpy(), fraction)
                    row[f"iou{round(fraction * 100)}"] = c["iou15"]
                per_image.append(row)
                if i < 8:
                    gallery.append({"sample_id": sid, "image": x, "fp32_cam": ref_maps[i], "cam": cam[0].cpu()})
            seed_all(cfg.seed)  # same perturbation RNG at the beginning of every branch
            q_result = quantus_metrics(model, torch.stack(q_images), q_targets,
                                      torch.stack(q_maps), self.cam_layer, cfg) if q_images else {
                                          "quantus_gini": [], "quantus_avg_sensitivity": [],
                                          "quantus_degenerate_perturbation_rate": []}
            q_ids = [r["sample_id"] for r in per_image[:cfg.quantus_size] if r["candidate_valid"]]
            save_json(destination / "quantus.json", {"sample_ids": q_ids, **q_result,
                "protocol": QUANTUS_PROTOCOL,
                "invalid_map_policy": "original invalid: excluded; degenerate noise CAM: sensitivity null, failure flag=1"})
            metrics = ["cosine", "spearman", "iou15", "iou10", "iou20", "deletion_auc", "insertion_auc"]
            result = {"method": name, "classification_accuracy": float((pred == y).float().mean()),
                      "macro_f1": float(f1.mean()), "test_n": len(y), "xai_n": len(per_image),
                      "invalid_candidate_map_rate": float(np.mean([not r["candidate_valid"] for r in per_image])),
                      "invalid_reference_map_rate": float(np.mean([not r["reference_valid"] for r in per_image])),
                      "estimated_bytes": (sum(t.numel() * t.element_size() for t in self.model.state_dict().values())
                                          if name == "fp32" else self.plans[name].get("estimated_bytes")),
                      "seconds": time.perf_counter() - started, "quantus_protocol": QUANTUS_PROTOCOL}
            for metric in metrics:
                result[metric] = mean_ci([r.get(metric) for r in per_image], cfg.seed, cfg.bootstrap_repeats)
                result[metric + "_both_correct"] = mean_ci([r.get(metric) for r in per_image if r["both_correct"]],
                                                           cfg.seed, cfg.bootstrap_repeats)
            for metric, values in q_result.items():
                result[metric] = mean_ci(values, cfg.seed, cfg.bootstrap_repeats)
            save_json(destination / "per_image.json", per_image)
            write_csv(destination / "per_image.csv", [{k: v for k, v in r.items() if not k.endswith("_curve")} for r in per_image])
            torch.save(gallery, destination / "gallery.pt")
            self._plot_gallery(gallery, destination / "heatmaps.png")
            save_json(destination / "summary.json", result)
            summary.append(result)
            del model
            print(f"Evaluated {name}: accuracy={result['classification_accuracy']:.4f}", flush=True)
        save_json(cfg.root / "results.json", summary)
        write_csv(cfg.root / "results.csv", [{k: (v["mean"] if isinstance(v, dict) and "mean" in v else v)
                                              for k, v in r.items()} for r in summary])
        return summary

    def _refresh_quantus(self, name, destination, saved, testx, targets):
        """Repair cached summaries under one protocol without rerunning full evaluation."""
        cfg = self.cfg
        started = time.perf_counter()
        model = self.model_for(name)
        images, classes, maps, ids = [], [], [], []
        for i in range(min(cfg.quantus_size, len(testx))):
            x, _, sid = testx[i]
            cam, valid, _ = gradcam(model, x[None].to(cfg.device), [targets[i]], self.cam_layer)
            if valid[0]:
                images.append(x)
                classes.append(targets[i])
                maps.append(cam[0].cpu())
                ids.append(sid)
        result = quantus_metrics(model, torch.stack(images), classes, torch.stack(maps), self.cam_layer, cfg) if images else {
            "quantus_gini": [], "quantus_avg_sensitivity": [], "quantus_degenerate_perturbation_rate": []}
        # Preserve the original Quantus artifact for traceability, once only.
        original_path = destination / "quantus_before_guard.json"
        if (destination / "quantus.json").exists() and not original_path.exists():
            save_json(original_path, load_json(destination / "quantus.json"))
        save_json(destination / "quantus.json", {"sample_ids": ids, **result, "protocol": QUANTUS_PROTOCOL,
            "invalid_map_policy": "original invalid: excluded; degenerate noise CAM: sensitivity null, failure flag=1"})
        updated = dict(saved)
        for key, values in result.items():
            updated[key] = mean_ci(values, cfg.seed, cfg.bootstrap_repeats)
        updated["quantus_protocol"] = QUANTUS_PROTOCOL
        updated["quantus_refresh_seconds"] = time.perf_counter() - started
        save_json(destination / "summary.json", updated)
        print(f"Refreshed Quantus only: {name}; saved classification/curves retained", flush=True)
        del model
        return updated

    @staticmethod
    def _plot_gallery(gallery, path):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(gallery), 3, figsize=(9, 3 * len(gallery)), squeeze=False)
        mean, std = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]
        for row, entry in zip(axes, gallery):
            row[0].imshow((entry["image"] * std + mean).clamp(0, 1).permute(1, 2, 0))
            row[1].imshow(entry["fp32_cam"], cmap="jet", vmin=0, vmax=1)
            row[2].imshow(entry["cam"], cmap="jet", vmin=0, vmax=1)
            for a in row:
                a.axis("off")
        for axis, title in zip(axes[0], ["Input", "FP32 Grad-CAM", "Candidate Grad-CAM"]):
            axis.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)

    def batch_sweep(self, batches=None):
        results = {}
        for batch in batches or self.cfg.profile_batch_sizes:
            results[batch] = self.profile(batch)
        names = list(next(iter(results.values()))["layers"])
        baseline = self.cfg.calibration_batch if self.cfg.calibration_batch in results else next(iter(results))
        rows = []
        for batch, result in results.items():
            for metric in ("accuracy_drop", "xai_drift"):
                a = [results[baseline]["layers"][k]["choices"]["4"][metric] for k in names]
                b = [result["layers"][k]["choices"]["4"][metric] for k in names]
                rho = float(spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else None
                rows.append({"batch": batch, "reference_batch": baseline, "metric_w4": metric,
                             "ranking_spearman": rho,
                             "profiling_seconds": sum(q["seconds"] for v in result["layers"].values() for q in v["choices"].values()),
                             "hessian_seconds": result["hessian"]["seconds"],
                             "scope": "fixed calibration ranges and images; classification/Hessian batching only; CAM B=1"})
        write_csv(self.cfg.root / "batch_sweep.csv", rows)
        return rows

    def sanity_check(self, method="fp32", n=None):
        self.calibrate()
        cfg = self.cfg
        ds = self.datasets["test_xai"]
        indices = stratified_indices([ds[i][1] for i in range(len(ds))],
                                     min(n or cfg.mprt_size, len(ds)), cfg.seed + 8)
        model = self.model_for(method)
        rows = []
        # B=1 to bound memory for 100-image, all-layer cascading test.
        for i in indices:
            x, _, sid = ds[i]
            with torch.no_grad():
                target = int(self.model(x[None].to(cfg.device)).argmax(1))
            for row in randomisation_test(model, x[None].to(cfg.device), [target], self.cam_layer, cfg.seed):
                rows.append({"sample_id": sid, **row})
        write_csv(cfg.root / "sanity" / f"{method}_mprt.csv", rows)
        return rows

    def benchmark(self, method="fp32", repeats=100, warmup=20):
        """B=1 logits-only simulated graph latency, not hardware low-bit speedup."""
        self.calibrate()
        model = self.model_for(method)
        x = self.datasets["test_xai"][0][0][None].to(self.cfg.device)
        synchronize = torch.cuda.synchronize if x.is_cuda else lambda: None
        times = []
        with torch.no_grad():
            for i in range(warmup + repeats):
                synchronize()
                t = time.perf_counter()
                model(x)
                synchronize()
                if i >= warmup:
                    times.append((time.perf_counter() - t) * 1000)
        result = {"method": method, "batch": 1, "median_ms": float(np.median(times)),
                  "p95_ms": float(np.quantile(times, .95)), "warmup": warmup, "repeats": repeats,
                  "scope": "logits-only FP32/fake-quant simulation; NOT native INT2/4/8 acceleration"}
        save_json(self.cfg.root / "latency" / f"{method}.json", result)
        return result
