from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xai_mpq.explanations import quantus_metrics
from test_scientific_protocol import quantized_pair


def fixture_inputs():
    _, model, _ = quantized_pair()
    x = torch.randn(2, 3, 8, 8)
    maps = torch.arange(128).reshape(2, 8, 8).float() / 128
    cfg = SimpleNamespace(noise_samples=2, noise_radius=.02, seed=42)
    return model, x, maps, cfg


def test_valid_original_zero_perturbed_map_is_missing_sensitivity_not_crash(monkeypatch):
    model, x, maps, cfg = fixture_inputs()
    def zero_cam(model, x, targets, layer):
        return torch.zeros(len(x), 8, 8), torch.zeros(len(x), dtype=torch.bool), torch.zeros(len(x), 3)
    monkeypatch.setattr("xai_mpq.explanations.gradcam", zero_cam)
    result = quantus_metrics(model, x, [0, 1], maps, "blocks.1", cfg)
    assert all(v is not None for v in result["quantus_gini"])
    assert result["quantus_avg_sensitivity"] == [None, None]
    assert result["quantus_degenerate_perturbation_rate"] == [1., 1.]


def test_invalid_draw_does_not_change_later_sample_and_preserves_rng(monkeypatch):
    model, x, maps, cfg = fixture_inputs()
    def conditional_cam(model, x, targets, layer):
        if int(targets[0]) == 0:
            return torch.zeros(1, 8, 8), torch.tensor([False]), torch.zeros(1, 3)
        cam = x[:, 0].abs()
        cam = (cam - cam.amin((1, 2), keepdim=True)) / (cam.amax((1, 2), keepdim=True) + 1e-6)
        return cam, torch.tensor([True]), torch.zeros(1, 3)
    monkeypatch.setattr("xai_mpq.explanations.gradcam", conditional_cam)
    before = np.random.get_state()
    all_ = quantus_metrics(model, x, [0, 1], maps, "blocks.1", cfg)
    after = np.random.get_state()
    single = quantus_metrics(model, x[1:], [1], maps[1:], "blocks.1", cfg)
    assert all_["quantus_avg_sensitivity"][1] == single["quantus_avg_sensitivity"][0]
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_original_degenerate_map_flagged_without_quantus_assertion():
    model, x, maps, cfg = fixture_inputs()
    result = quantus_metrics(model, x, [0, 1], torch.zeros_like(maps), "blocks.1", cfg)
    assert all(values == [None, None] for values in result.values())


def test_unexpected_callback_assertion_not_swallowed(monkeypatch):
    model, x, maps, cfg = fixture_inputs()
    def wrong_shape(*args, **kwargs):
        raise AssertionError("unexpected shape bug")
    monkeypatch.setattr("xai_mpq.explanations.gradcam", wrong_shape)
    with pytest.raises(AssertionError, match="unexpected shape bug"):
        quantus_metrics(model, x, [0, 1], maps, "blocks.1", cfg)
