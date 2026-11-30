import copy
import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from xai_mpq.allocation import lampq_native, solve_ilp
from xai_mpq.data import HFSamples, duplicate_audit, split_validation, stratified_indices
from xai_mpq.explanations import (compare_maps, gradcam, perturbation_curves,
                                 quantus_metrics, randomisation_test, top_mask)
from xai_mpq.profiling import hessian_traces
from xai_mpq.quantization import (calibrate, enable_hessian, estimated_bytes,
                                  make_quantized, quant_dequant, quantizable_layers,
                                  storage_spec)


class TinyNet(nn.Module):
    def __init__(self, classes=3):
        super().__init__()
        self.blocks = nn.Sequential(nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Hardswish()),
                                    nn.Sequential(nn.Conv2d(4, 6, 3, padding=1), nn.Hardswish()))
        self.classifier = nn.Linear(6, classes)

    def forward(self, x):
        return self.classifier(self.blocks(x).mean((2, 3)))


def samples(n=6):
    g = torch.Generator().manual_seed(6)
    return TensorDataset(torch.randn(n, 3, 8, 8, generator=g), torch.arange(n) % 3, torch.arange(n))


def quantized_pair():
    torch.manual_seed(4)
    model = enable_hessian(TinyNet()).eval()
    scales = calibrate(model, DataLoader(samples(), batch_size=2), "cpu")
    plan = {name: 4 for name in quantizable_layers(model)}
    return model, make_quantized(model, plan, scales), scales


def test_stratification_exact_balanced_and_reproducible():
    labels = [0] * 70 + [1] * 20 + [2] * 10
    ids = stratified_indices(labels, 17, 42)
    assert len(ids) == len(set(ids)) == 17
    assert ids == stratified_indices(labels, 17, 42)
    counts = [sum(labels[i] == k for i in ids) for k in range(3)]
    assert max(counts) - min(counts) <= 1
    assert len(stratified_indices(labels, 512, 42)) == len(labels)


def test_validation_disjoint_and_all_classes_present():
    labels = [0] * 20 + [1] * 20 + [2] * 20
    tr, va = split_validation(labels, .1, 42)
    assert not set(tr) & set(va)
    assert set(tr) | set(va) == set(range(60))
    assert {labels[i] for i in va} == {0, 1, 2}


@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_weight_quantization_grid_and_channel_independence(bits):
    w = torch.tensor([[1., .13, -.46], [100., -31., 5.]])
    q = quant_dequant(w, bits, per_channel=True)
    scale = w.abs().max(1, keepdim=True).values / (2 ** (bits - 1) - 1)
    assert torch.allclose(q / scale, (q / scale).round(), atol=1e-3)
    assert torch.allclose(q[0], quant_dequant(w[:1], bits, per_channel=True)[0])


def test_quantization_isolated_complete_and_gradient_available():
    fp, _, scales = quantized_pair()
    before = copy.deepcopy(fp.state_dict())
    q = make_quantized(fp, {name: 4 for name in quantizable_layers(fp)}, scales)
    assert all(torch.equal(value, fp.state_dict()[name]) for name, value in before.items())
    x = samples()[0][0][None].requires_grad_(True)
    gradient = torch.autograd.grad(q(x).sum(), x)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    with pytest.raises(ValueError):
        make_quantized(fp, {}, scales)


def test_affine_calibration_independent_of_batch_partition():
    fp = enable_hessian(TinyNet()).eval()
    a = calibrate(fp, DataLoader(samples(), batch_size=2), "cpu")
    b = calibrate(fp, DataLoader(samples(), batch_size=4), "cpu")
    for name in a:
        assert a[name]["zero_point"] == b[name]["zero_point"]
        assert a[name]["scale"] == pytest.approx(b[name]["scale"], rel=1e-5)


def test_hard_activations_preserve_forward():
    original = TinyNet().eval()
    altered = enable_hessian(copy.deepcopy(original))
    x = torch.randn(2, 3, 8, 8)
    assert torch.allclose(original(x), altered(x), atol=1e-7)


def test_hutchinson_matches_explicit_quadratic_and_batch_weighting():
    class QuadraticNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1, 2, bias=False)
        def forward(self, x):
            return self.fc(x)
    model = QuadraticNet().double().eval()
    x = torch.tensor([[1.], [2.], [3.], [4.], [5.]], dtype=torch.double)
    y = torch.tensor([0, 1, 0, 1, 0])
    ds = TensorDataset(x, y, torch.arange(5))
    # Two parameters: many cheap probes approximate analytic trace.
    a = hessian_traces(model, DataLoader(ds, batch_size=2), "cpu", 128, 42)
    b = hessian_traces(model, DataLoader(ds, batch_size=5), "cpu", 128, 42)
    assert a["layers"]["fc"]["trace"] == pytest.approx(b["layers"]["fc"]["trace"], rel=1e-8)
    w = model.fc.weight.detach().requires_grad_(True)
    h = torch.autograd.functional.hessian(lambda z: nn.functional.cross_entropy(x @ z.T, y), w)
    exact = h.reshape(2, 2).trace().item()
    assert a["layers"]["fc"]["trace"] == pytest.approx(exact, rel=.25)


def test_mobilenet_native_hessian_no_sigmoid_fallback():
    import timm
    model = enable_hessian(timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=3)).eval()
    ds = TensorDataset(torch.randn(1, 3, 32, 32), torch.tensor([1]), torch.tensor([0]))
    result = hessian_traces(model, DataLoader(ds, batch_size=1), "cpu", 1, 42)
    assert set(result["layers"]) == set(quantizable_layers(model))
    assert all(np.isfinite(v["trace"]) for v in result["layers"].values())


def test_real_mobilenet_224_quantized_gradcam_spatial_shape():
    import timm
    from xai_mpq.explanations import choose_cam_layer
    model = enable_hessian(timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=38)).eval()
    x = torch.randn(1, 3, 224, 224)
    ds = TensorDataset(x, torch.tensor([0]), torch.tensor([0]))
    scales = calibrate(model, DataLoader(ds, batch_size=1), "cpu")
    layer, shape = choose_cam_layer(model, 224, "cpu")
    assert shape[-2:] == [7, 7]
    assert layer != "conv_head"
    plan = {name: (2 if "se." in name else 8) for name in quantizable_layers(model)}
    candidate = make_quantized(model, plan, scales)
    cam, valid, logits = gradcam(candidate, x, [0], layer)
    assert logits.shape == (1, 38)
    assert cam.shape == (1, 224, 224)
    assert torch.isfinite(cam).all()


def test_gradcam_uses_candidate_and_rejects_pooled_features():
    fp, q, _ = quantized_pair()
    x = torch.randn(1, 3, 8, 8)
    a, _, _ = gradcam(fp, x, [0], "blocks.1")
    b, _, _ = gradcam(q, x, [0], "blocks.1")
    assert a.shape == b.shape == (1, 8, 8)
    assert torch.isfinite(b).all()
    with pytest.raises(ValueError):
        gradcam(q, x, [0], "classifier")


def test_degenerate_maps_never_look_identical():
    result = compare_maps(np.zeros((8, 8)), np.zeros((8, 8)))
    assert result["cosine"] is None and not result["valid_pair"]
    assert top_mask(np.zeros(100), .15).sum() == 15


def test_map_metrics_identical_and_disjoint():
    x = np.arange(100, dtype=float).reshape(10, 10)
    same = compare_maps(x, x)
    assert same["cosine"] == pytest.approx(1)
    assert same["spearman"] == pytest.approx(1)
    assert same["iou15"] == 1
    assert compare_maps(x, x[::-1, ::-1])["iou15"] == 0


def test_faithfulness_endpoints_use_the_given_model():
    _, model, _ = quantized_pair()
    x = torch.randn(1, 3, 8, 8)
    result = perturbation_curves(model, x, 0, torch.arange(64).reshape(8, 8).float(), 4)
    with torch.no_grad():
        start = float(model(x).softmax(1)[0, 0])
        baseline = float(model(torch.zeros_like(x)).softmax(1)[0, 0])
    assert result["deletion_curve"][0] == pytest.approx(start)
    assert result["insertion_curve"][-1] == pytest.approx(start)
    assert result["deletion_curve"][-1] == pytest.approx(baseline)


def test_ilp_matches_bruteforce_and_detects_infeasibility():
    costs = {"a": {2: 9., 4: 3., 8: 0.}, "b": {2: 8., 4: 1., 8: 0.}}
    spec = {"fixed_bytes": 7, "weights": {"a": 40, "b": 80}}
    result = solve_ilp(costs, spec, 67)
    feasible = [(costs["a"][a] + costs["b"][b], a, b) for a, b in itertools.product([2, 4, 8], repeat=2)
                if estimated_bytes(spec, {"a": a, "b": b}) <= 67]
    assert sum(costs[k][b] for k, b in result["plan"].items()) == min(v[0] for v in feasible)
    assert solve_ilp(costs, spec, 10)["status"] == "infeasible"


def test_lampq_denominator_and_16bit_priority():
    profile = {"layers": {"a": {"numel": 10, "choices": {
        "4": {"sqnr_db": 39.9}, "8": {"sqnr_db": 40.}, "16": {"sqnr_db": 60.}}},
        "b": {"numel": 90, "choices": {"4": {"sqnr_db": 20.}, "8": {"sqnr_db": 40.}, "16": {"sqnr_db": 40.}}}}}
    result = lampq_native(profile)
    assert result["scores"]["a"]["C16"] == pytest.approx((40 - 60) / 60 * .9 ** 4)
    assert result["plan"]["a"] == 16  # both thresholds satisfied, 16 wins


def test_storage_includes_float_state_and_metadata():
    model, _, _ = quantized_pair()
    spec = storage_spec(model)
    plan = {k: 2 for k in spec["weights"]}
    assert spec["fixed_bytes"] > 0
    assert estimated_bytes(spec, plan) > sum(spec["weights"].values()) * 2 / 8


def test_quantus_callback_and_noise_metric_integration():
    _, model, _ = quantized_pair()
    x = torch.randn(2, 3, 8, 8)
    maps, valid, _ = gradcam(model, x, [0, 1], "blocks.1")
    # Nonconstant known maps also test Quantus shape handling independent of CAM luck.
    maps = torch.arange(128).reshape(2, 8, 8).float() / 128
    cfg = SimpleNamespace(noise_samples=2, noise_radius=.02)
    result = quantus_metrics(model, x, [0, 1], maps, "blocks.1", cfg)
    assert len(result["quantus_gini"]) == len(result["quantus_avg_sensitivity"]) == 2
    assert all(v is None or np.isfinite(v) for a in result.values() for v in a)


def test_mprt_does_not_mutate_original_and_quantizes_random_weights():
    _, model, _ = quantized_pair()
    state = copy.deepcopy(model.state_dict())
    result = randomisation_test(model, torch.randn(1, 3, 8, 8), [0], "blocks.1", 42)
    assert len(result) == 3
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())


def test_duplicate_audit_blocks_train_test_leakage(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (8, 8), "green")
    raw = {"train": [{"image": im}], "test": [{"image": im.copy()}]}
    with pytest.raises(ValueError, match="leakage"):
        duplicate_audit(raw, {"train": ("train", [0]), "test": ("test", [0])}, tmp_path)
