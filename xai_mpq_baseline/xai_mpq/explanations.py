"""Grad-CAM of each model itself; fixed class across FP32/quantized drift pairs."""
import math
import warnings

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F


def normalize_map(a):
    a = a.float()
    flat = a.flatten(1)
    lo = flat.min(1).values[:, None, None]
    hi = flat.max(1).values[:, None, None]
    valid = (hi - lo).flatten() > 1e-12
    return (a - lo) / (hi - lo).clamp_min(1e-12), valid


def gradcam(model, x, targets, layer="blocks.6"):
    maps, valid, logits, _ = gradcam_raw(model, x, targets, layer)
    return maps, valid, logits


def gradcam_raw(model, x, targets, layer="blocks.6"):
    """Grad-CAM plus the raw (pre-upsample, pre-normalisation) CAM.

    Batched calls are per-sample exact in eval mode: logits of sample i do not
    depend on sample j, so d(sum_i z_i,c_i)/dA_i = dz_i,c_i/dA_i.
    """
    module = model.get_submodule(layer)
    captured = []
    handle = module.register_forward_hook(lambda m, i, o: captured.append(o))
    try:
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            logits = model(x)
            if len(captured) != 1 or captured[0].ndim != 4:
                raise ValueError("Attribution layer must run once and produce NCHW")
            feature = captured[0]
            if min(feature.shape[-2:]) <= 1:
                raise ValueError("Grad-CAM needs spatial features, not a pooled 1x1 head")
            targets = torch.as_tensor(targets, device=x.device, dtype=torch.long)
            grads = torch.autograd.grad(logits.gather(1, targets[:, None]).sum(), feature)[0]
            raw = (feature * grads.mean((2, 3), keepdim=True)).sum(1).relu()
            cam = F.interpolate(raw[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            maps, valid = normalize_map(cam)
        return maps.detach(), valid.detach(), logits.detach(), raw.detach()
    finally:
        handle.remove()


def choose_cam_layer(model, image_size, device):
    """Last top-level spatial backbone stage; never conv_head after global pool."""
    found, handles = [], []
    def record(name):
        def hook(m, i, out):
            if isinstance(out, torch.Tensor) and out.ndim == 4 and min(out.shape[-2:]) > 1:
                found.append((name, list(out.shape)))
        return hook
    try:
        for name, m in model.named_modules():
            if name.startswith("blocks.") and len(name.split(".")) == 2:
                handles.append(m.register_forward_hook(record(name)))
        with torch.no_grad():
            model(torch.zeros(1, 3, image_size, image_size, device=device))
    finally:
        for h in handles:
            h.remove()
    if not found:
        raise ValueError("No spatial timm MobileNetV3 block found")
    return found[-1]


def top_mask(a, fraction):
    a = np.asarray(a).reshape(-1)
    n = max(1, math.ceil(len(a) * fraction))
    # Stable exact-k tie breaking, recorded in protocol. Degenerate maps excluded upstream.
    ids = np.argsort(-a, kind="stable")[:n]
    mask = np.zeros(len(a), dtype=bool)
    mask[ids] = True
    return mask


def compare_maps(reference, candidate, topk=.15):
    a, b = np.asarray(reference).reshape(-1), np.asarray(candidate).reshape(-1)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.ptp(a) <= 1e-12 or np.ptp(b) <= 1e-12:
        return {"cosine": None, "spearman": None, "iou15": None, "valid_pair": False}
    ma, mb = top_mask(a, topk), top_mask(b, topk)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rho = float(spearmanr(a, b).statistic)
    return {"cosine": float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
            "spearman": rho, "iou15": float((ma & mb).sum() / (ma | mb).sum()), "valid_pair": True}


def perturbation_curves(model, x, target, attribution, steps=20):
    """Deletion/insertion target softmax AUC. Normalized zero = ImageNet mean RGB.

    Rank spatial pixels; replace all channels. Same model, target, baseline and
    steps across methods. Endpoints 0% and 100% are included.
    """
    order = torch.argsort(attribution.flatten(), descending=True, stable=True)
    total = order.numel()
    fractions = np.linspace(0, 1, steps + 1)
    deletion, insertion = [], []
    with torch.no_grad():
        for f in fractions:
            mask = torch.zeros(total, device=x.device, dtype=torch.bool)
            mask[order[:round(f * total)]] = True
            mask = mask.reshape(1, 1, *x.shape[-2:])
            deleted, inserted = x.masked_fill(mask, 0), x.masked_fill(~mask, 0)
            probs = model(torch.cat([deleted, inserted])).softmax(1)[:, target]
            deletion.append(float(probs[0]))
            insertion.append(float(probs[1]))
    return {"deletion_auc": float(np.trapezoid(deletion, fractions)),
            "insertion_auc": float(np.trapezoid(insertion, fractions)),
            "deletion_curve": deletion, "insertion_curve": insertion}


def quantus_metrics(model, x, targets, maps, layer, cfg):
    """Per-image Quantus metrics, with explicit degenerate-perturbation failures.

    A valid original CAM may become constant after noise. Keep its Gini, mark
    AvgSensitivity null and report the failure; do not fabricate attribution noise
    or disable Quantus assertions. Unexpected shape/model errors still propagate.
    """
    import quantus
    device = next(model.parameters()).device

    class DegeneratePerturbedMap(Exception):
        pass

    def explain(model, inputs, targets, **kwargs):
        # Quantus MPRT may pass a randomized deepcopy: do not close over original.
        device_ = next(model.parameters()).device
        inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device_)
        outputs = []
        for image, target in zip(inputs, targets):
            cam, valid, _ = gradcam(model.eval(), image[None], [int(target)], layer)
            if not bool(valid[0]) or not torch.isfinite(cam).all():
                raise DegeneratePerturbedMap("Constant/nonfinite CAM under input perturbation")
            outputs.append(cam.cpu().numpy())
        return np.concatenate(outputs)[:, None]
    result = {"quantus_gini": [], "quantus_avg_sensitivity": [],
              "quantus_degenerate_perturbation_rate": []}
    rng_state = np.random.get_state()
    try:
        for i in range(len(x)):
            a = maps[i:i + 1].cpu().numpy()[:, None]
            if not np.isfinite(a).all() or np.ptp(a) <= 1e-12:
                result["quantus_gini"].append(None)
                result["quantus_avg_sensitivity"].append(None)
                result["quantus_degenerate_perturbation_rate"].append(None)
                continue
            # Isolate samples: an early degenerate draw must not change RNG for
            # later images. Seed depends on original image/target, not bit plan
            # or position after invalid maps were filtered out.
            import hashlib
            digest = hashlib.sha256(x[i].detach().cpu().contiguous().numpy().tobytes()
                                    + str(int(targets[i])).encode()).digest()
            sample_seed = (getattr(cfg, "seed", 42) + int.from_bytes(digest[:4], "little")) % 2**32
            np.random.seed(sample_seed)
            args = dict(model=model, x_batch=x[i:i + 1].cpu().numpy(), y_batch=np.asarray(targets[i:i + 1]),
                        a_batch=a, channel_first=True, explain_func=explain, device=str(device), batch_size=1)
            gini = quantus.Sparseness(normalise=False, abs=True, disable_warnings=True)(**args)
            value = float(np.asarray(gini).reshape(-1)[0])
            result["quantus_gini"].append(value if np.isfinite(value) else None)
            invalid = False
            try:
                scores = quantus.AvgSensitivity(nr_samples=cfg.noise_samples, normalise=False,
                    abs=False, lower_bound=cfg.noise_radius, upper_bound=None,
                    disable_warnings=True)(**args)
                value = float(np.asarray(scores).reshape(-1)[0])
            except DegeneratePerturbedMap:
                value, invalid = None, True
            result["quantus_avg_sensitivity"].append(value if value is not None and np.isfinite(value) else None)
            result["quantus_degenerate_perturbation_rate"].append(float(invalid))
    finally:
        np.random.set_state(rng_state)
    return result


def randomisation_test(model, x, targets, layer, seed):
    """Cascading output-to-input MPRT, Conv/Linear only; fixed activation ranges.

    Custom explicit test (not Quantus' MPRT): report every randomized layer;
    recalibration disabled so comparison isolates learned parameter dependence.
    """
    import copy
    from torch import nn
    randomized = copy.deepcopy(model).eval()
    reference, refvalid, _ = gradcam(model, x, targets, layer)
    rows = []
    device_ids = [x.device.index or 0] if x.is_cuda else []
    with torch.random.fork_rng(devices=device_ids):
        torch.manual_seed(seed)
        ops = [(n, m) for n, m in randomized.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        for name, module in reversed(ops):
            module.reset_parameters()
            # Maintain a quantized model after resetting its underlying weights.
            parent_name = name.rpartition(".")[0]
            parent = randomized.get_submodule(parent_name) if parent_name else randomized
            if hasattr(parent, "bits"):
                from .quantization import quant_dequant
                with torch.no_grad():
                    module.weight.copy_(quant_dequant(module.weight, parent.bits, per_channel=True))
            cam, valid, _ = gradcam(randomized, x, targets, layer)
            for i in range(len(x)):
                rows.append({"randomized_through": name, "sample_position": i,
                             "reference_valid": bool(refvalid[i]), "randomized_valid": bool(valid[i]),
                             **compare_maps(reference[i].cpu(), cam[i].cpu())})
    return rows
