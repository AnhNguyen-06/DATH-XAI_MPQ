import importlib.util
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def setup_module_(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "colab_setup.py"
    spec = importlib.util.spec_from_file_location("colab_setup_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "restart_marker", lambda: tmp_path / "restart.json")
    return module


def test_installer_preserves_cuda_stack_and_requires_restart(setup_module_, monkeypatch, tmp_path):
    module = setup_module_
    before = {"torch": "2.12.0+cu130", "torchvision": "0.27.0+cu130", "torchaudio": "2.12.0+cu130",
              "triton": "3.6.0", "numpy": "2.4.0"}
    after = dict(before, numpy="2.3.5", quantus="0.6.0")
    versions = iter([before, after])
    monkeypatch.setattr(module, "installed_versions", lambda: next(versions))
    captured = []
    def pip_run(args, check):
        constraints = Path(args[args.index("-c") + 1]).read_text()
        assert all(f"{name}=={before[name]}" in constraints for name in module.TORCH_STACK)
        captured.append(args)
    monkeypatch.setattr(module.subprocess, "run", pip_run)
    with pytest.raises(RuntimeError, match="Restart session"):
        module.install_for_colab(tmp_path / "source with spaces")
    assert len(captured) == 1
    assert captured[0][captured[0].index("-r") + 1].endswith("requirements-colab.txt")
    with pytest.raises(RuntimeError, match="Restart session"):
        module.require_fresh_kernel()
    old_pid = module.os.getpid()
    monkeypatch.setattr(module.os, "getpid", lambda: old_pid + 1)
    module.require_fresh_kernel()


def test_unchanged_environment_can_proceed(setup_module_, monkeypatch, tmp_path):
    module = setup_module_
    versions = {"torch": "2.8.0", "torchvision": "0.23.0"}
    monkeypatch.setattr(module, "installed_versions", lambda: versions)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: None)
    module.install_for_colab(tmp_path)
    assert not module.restart_marker().exists()


def test_pip_conflict_does_not_continue_to_import(setup_module_, monkeypatch, tmp_path):
    module = setup_module_
    monkeypatch.setattr(module, "installed_versions", lambda: {"torch": "2.8.0", "torchvision": "0.23.0"})
    def fail(*a, **k):
        raise subprocess.CalledProcessError(1, a[0])
    monkeypatch.setattr(module.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        module.install_for_colab(tmp_path)
    assert not module.restart_marker().exists()
