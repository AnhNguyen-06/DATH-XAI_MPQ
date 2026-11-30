import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import loader
from .explanations import compare_maps, gradcam
from .quantization import make_quantized, quant_dequant, quantizable_layers
from .utils import fingerprint, load_json, save_json


@torch.no_grad()
def predictions(model, data_loader, device):
    outputs, labels, ids = [], [], []
    for x, y, sample_ids in data_loader:
        outputs.append(model(x.to(device)).cpu())
        labels.append(y)
        ids.extend(sample_ids)
    return torch.cat(outputs), torch.cat(labels), ids


def hessian_traces(model, data_loader, device, probes, seed):
    """Simultaneous-block Hutchinson estimator, sample-weighted mean CE Hessian.

    E[v_i^T (H v)_i] = trace(H_ii). Cross-block terms vanish in expectation.
    Reuse the same global Rademacher vector for each probe across batches, so
    changing batching does not change the probe itself. No Fisher fallback.
    """
    if probes < 1:
        raise ValueError("hessian_probes must be positive")
    layers = quantizable_layers(model)
    weights = [m.weight for m in layers.values()]
    estimates = np.zeros((probes, len(weights)), dtype=np.float64)
    total = 0
    started = time.perf_counter()
    for x, y, _ in data_loader:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y, reduction="mean")
        first = torch.autograd.grad(loss, weights, create_graph=True)
        for p in range(probes):
            generator = torch.Generator(device=device).manual_seed(seed + p)
            vectors = [(torch.randint(0, 2, w.shape, generator=generator, device=device,
                                      dtype=torch.int64).to(w.dtype) * 2 - 1) for w in weights]
            dot = sum((g * v).sum() for g, v in zip(first, vectors))
            try:
                hvp = torch.autograd.grad(dot, weights, retain_graph=p < probes - 1)
            except RuntimeError as exc:
                raise RuntimeError("Hessian HVP failed; no substitution by Fisher/smoothed activations") from exc
            estimates[p] += np.asarray([float((h.detach() * v).sum()) for h, v in zip(hvp, vectors)]) * len(x)
        total += len(x)
    estimates /= total
    return {"layers": {name: {"trace": float(estimates[:, i].mean()),
                             "trace_probe_std": float(estimates[:, i].std()),
                             "numel": weights[i].numel(), "probe_values": estimates[:, i].tolist()}
                       for i, name in enumerate(layers)},
            "probes": probes, "samples": total, "seconds": time.perf_counter() - started,
            "estimator": "simultaneous-block Hutchinson; mean CE; sample-weighted; fixed vectors across batches",
            "negative_trace_policy": "retain raw trace; clamp to zero only in nonnegative ILP distortion"}


def collect_maps(model, dataset, layer, cfg, targets=None):
    maps, valid, predictions_, ids = [], [], [], []
    device = cfg.device
    for i in range(len(dataset)):
        x, _, sid = dataset[i]
        x = x[None].to(device)
        if targets is None:
            with torch.no_grad():
                target = int(model(x).argmax(1))
        else:
            target = int(targets[i])
        cam, ok, logits = gradcam(model, x, [target], layer)
        maps.append(cam[0].cpu())
        valid.append(bool(ok[0]))
        predictions_.append(int(logits.argmax(1)))
        ids.append(sid)
    return torch.stack(maps), valid, predictions_, ids


def profile(model, datasets, scales, cam_layer, cfg, checkpoint_sha, batch=None):
    """Single-layer weight perturbation around F'=W32/A8, shared activation ranges."""
    batch = batch or cfg.calibration_batch
    destination = cfg.root / f"profile_b{batch}.json"
    layers = quantizable_layers(model)
    signature = fingerprint({"checkpoint": checkpoint_sha, "scales": scales, "batch": batch,
                             "config": cfg.to_dict(), "cam_layer": cam_layer})
    result = load_json(destination) if destination.exists() else {"signature": signature, "layers": {}}
    if result["signature"] != signature:
        raise ValueError("Profiling inputs changed; choose a new output directory")
    cal_loader = loader(datasets["calibration"], batch, cfg)
    base_plan = {name: 32 for name in layers}
    reference = make_quantized(model, base_plan, scales).to(cfg.device).eval()
    ref_logits, labels, cal_ids = predictions(reference, cal_loader, cfg.device)
    ref_acc = float((ref_logits.argmax(1) == labels).float().mean())
    ref_maps, ref_valid, targets, xai_ids = collect_maps(reference, datasets["profile_xai"], cam_layer, cfg)
    result.update({"reference": "W32/A8", "reference_acc": ref_acc,
                   "calibration_ids": cal_ids, "xai_ids": xai_ids,
                   "xai_target_policy": "fixed F' predicted class; reference F'=W32/A8",
                   "reference_invalid_map_count": sum(not v for v in ref_valid)})
    del reference
    if "hessian" not in result:
        result["hessian"] = hessian_traces(model, cal_loader, cfg.device, cfg.hessian_probes, cfg.seed)
        save_json(destination, result)
    for index, (name, module) in enumerate(layers.items()):
        if name in result["layers"]:
            continue
        record = {"numel": module.weight.numel(), "choices": {}}
        for bit in (2, 4, 8, 16):
            started = time.perf_counter()
            if cfg.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            plan = dict(base_plan, **{name: bit})
            candidate = make_quantized(model, plan, scales).to(cfg.device).eval()
            logits, y, ids = predictions(candidate, cal_loader, cfg.device)
            if ids != cal_ids or not torch.equal(labels, y):
                raise ValueError("Profiling samples/order changed")
            acc = float((logits.argmax(1) == y).float().mean())
            # Equation (1): log10(mean over samples of signal/noise power ratio).
            signal = ref_logits.double().square().mean(1).clamp_min(1e-30)
            noise = (ref_logits.double() - logits.double()).square().mean(1).clamp_min(1e-30)
            sqnr = float(10 * torch.log10((signal / noise).mean()))
            maps, valid, _, mids = collect_maps(candidate, datasets["profile_xai"], cam_layer, cfg, targets)
            if mids != xai_ids:
                raise ValueError("XAI profiling order changed")
            drift = []
            for a, b in zip(ref_maps, maps):
                comparison = compare_maps(a.numpy(), b.numpy(), cfg.topk)
                # Invalid attribution receives maximal profiling penalty; never looks perfect.
                drift.append(1 - comparison["iou15"] if comparison["valid_pair"] else 1.0)
            error = float((module.weight.detach() - quant_dequant(module.weight, bit, per_channel=True)).square().sum())
            record["choices"][str(bit)] = {
                "accuracy": acc, "accuracy_drop": ref_acc - acc, "xai_drift": float(np.mean(drift)),
                "invalid_map_count": sum(not v for v in valid), "sqnr_db": sqnr,
                "weight_squared_error": error,
                "seconds": time.perf_counter() - started,
                "peak_vram_bytes": torch.cuda.max_memory_allocated() if cfg.device.startswith("cuda") else None}
            del candidate
        result["layers"][name] = record
        save_json(destination, result)
        print(f"Profiling B={batch}: {index + 1}/{len(layers)} {name}", flush=True)
    return result
