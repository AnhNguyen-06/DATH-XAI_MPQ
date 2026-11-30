"""Simulation only: per-output-channel symmetric W, per-tensor affine input A8.

Conv/Linear inputs are quantized; BN, residual additions, pooling and nonlinear
operations remain FP32. This is NOT an integer-only HAWQ deployment graph.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def quant_dequant(x, bits, scale=None, per_channel=False, ste=False):
    if bits >= 32:
        return x
    if bits < 2:
        raise ValueError("At least 2 signed bits required")
    qmax = 2 ** (bits - 1) - 1
    if scale is None:
        dims = tuple(range(1, x.ndim)) if per_channel else None
        maximum = x.detach().abs().amax(dim=dims, keepdim=True) if dims else x.detach().abs().max()
        scale = (maximum / qmax).clamp_min(torch.finfo(x.dtype).eps)
    q = (x / scale).round().clamp(-qmax, qmax) * scale
    return x + (q - x).detach() if ste else q


class FakeQuantOp(nn.Module):
    def __init__(self, op, bits, activation_scale):
        super().__init__()
        self.op = op
        self.bits = int(bits)
        self.register_buffer("activation_scale", torch.tensor(activation_scale["scale"]).float())
        self.register_buffer("activation_zero_point", torch.tensor(activation_scale["zero_point"]).float())
        with torch.no_grad():
            self.op.weight.copy_(quant_dequant(self.op.weight, bits, per_channel=True))

    def forward(self, x):
        # Identity STE for input quantizer. Forward is rounded, backward is surrogate.
        quantized = ((x / self.activation_scale + self.activation_zero_point).round().clamp(0, 255)
                     - self.activation_zero_point) * self.activation_scale
        x = x + (quantized - x).detach()
        return self.op(x)


def quantizable_layers(model):
    return {name: m for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}


def install(model, name, module):
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, module)


def make_quantized(fp32, bit_plan, scales):
    model = copy.deepcopy(fp32).eval()
    layers = quantizable_layers(model)
    if set(bit_plan) != set(layers) or set(scales) != set(layers):
        raise ValueError("Every Conv/Linear must have an explicit bit and activation scale")
    for name, op in layers.items():
        install(model, name, FakeQuantOp(op, bit_plan[name], scales[name]))
    return model


PERCENTILE_SAMPLE = 1_000_000  # torch.quantile input cap; deterministic stride subsample


def _tails(values, percentile):
    flat = values.detach().float().reshape(-1)
    if flat.numel() > PERCENTILE_SAMPLE:
        flat = flat[::math.ceil(flat.numel() / PERCENTILE_SAMPLE)]
    q = torch.quantile(flat, torch.tensor([1 - percentile / 100, percentile / 100], device=flat.device))
    return float(q[0]), float(q[1])


def calibrate(model, data_loader, device, method="minmax", percentile=99.99):
    """Per-tensor affine input ranges for every Conv/Linear.

    minmax: global min/max over the calibration set (legacy behaviour).
    percentile: per-batch lower/upper percentiles, averaged over batches
    (sample-weighted), always widened to include 0 so zero stays exact.
    """
    if method not in {"minmax", "percentile"}:
        raise ValueError(f"Unknown calibration method {method}")
    ranges = {k: [0.0, 0.0] for k in quantizable_layers(model)}
    sums = {k: [0.0, 0.0, 0] for k in ranges}
    handles = []
    def hook_for(name):
        def observe(module, args):
            if method == "minmax":
                ranges[name][0] = min(ranges[name][0], float(args[0].detach().min()))
                ranges[name][1] = max(ranges[name][1], float(args[0].detach().max()))
            else:
                lo, hi = _tails(args[0], percentile)
                n = args[0].shape[0]
                sums[name][0] += lo * n
                sums[name][1] += hi * n
                sums[name][2] += n
        return observe
    try:
        for name, layer in quantizable_layers(model).items():
            handles.append(layer.register_forward_pre_hook(hook_for(name)))
        with torch.no_grad():
            for x, _, _ in data_loader:
                model(x.to(device))
    finally:
        for handle in handles:
            handle.remove()
    if method == "percentile":
        for name, (lo, hi, n) in sums.items():
            if n == 0:
                raise RuntimeError(f"Layer {name} never ran during calibration")
            ranges[name] = [min(0.0, lo / n), max(0.0, hi / n)]
    result = {}
    for name, (lo, hi) in ranges.items():
        scale = max((hi - lo) / 255, torch.finfo(torch.float32).eps)
        result[name] = {"scale": scale, "zero_point": max(0, min(255, round(-lo / scale)))}
    return result


def storage_spec(fp32):
    """Ideal packed W payload + FP32 other state + W scales + A scales.

    No claim of actual serialized/packed artifact size. Symmetric quantizers have
    Weight zero_point=0. Include buffers (e.g. BN), biases, quantizer metadata.
    """
    layers = quantizable_layers(fp32)
    weight_keys = {name + ".weight" for name in layers}
    fixed = sum(t.numel() * t.element_size() for k, t in fp32.state_dict().items()
                if k not in weight_keys)
    fixed += sum((m.weight.shape[0] + 2) * 4 for m in layers.values())
    return {"fixed_bytes": fixed, "weights": {k: m.weight.numel() for k, m in layers.items()},
            "description": "estimated packed W + FP32 non-W state + FP32 per-channel W scales/input A scales"}


def estimated_bytes(spec, plan):
    if set(plan) != set(spec["weights"]):
        raise ValueError("Incomplete storage bit plan")
    return spec["fixed_bytes"] + sum(math.ceil(n * plan[k] / 8) for k, n in spec["weights"].items())


class ExactHardSigmoid(nn.Module):
    def forward(self, x):
        return torch.clamp(x + 3, 0, 6) / 6


class ExactHardSwish(nn.Module):
    def forward(self, x):
        return x * (torch.clamp(x + 3, 0, 6) / 6)


def enable_hessian(model):
    """Equivalent piecewise formulas, not sigmoid smoothing. Verify logits match.

    Native hard-activation double backward is unavailable in some torch versions.
    Avoid inplace activations so gradients can safely support Grad-CAM and HVP.
    """
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Hardsigmoid):
            install(model, name, ExactHardSigmoid())
        elif isinstance(module, nn.Hardswish):
            install(model, name, ExactHardSwish())
        elif hasattr(module, "inplace"):
            module.inplace = False
    return model
