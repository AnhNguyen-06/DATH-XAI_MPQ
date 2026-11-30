"""Install research dependencies without replacing Colab's preinstalled torch stack.

Stdlib only: never import torch in the live notebook before dependency setup.
"""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TORCH_STACK = ("torch", "torchvision", "torchaudio", "triton")
RESTART_MESSAGE = (
    "Dependencies changed in this kernel. Select Runtime > Restart session, "
    "then rerun initialization and configuration. Do not retry import torch "
    "in the same kernel."
)


def installed_versions():
    return {d.metadata["Name"].lower().replace("_", "-"): d.version
            for d in metadata.distributions() if d.metadata["Name"]}


def restart_marker():
    return Path(tempfile.gettempdir()) / "xai_mpq_colab_restart.json"


def require_fresh_kernel():
    path = restart_marker()
    if path.exists() and json.loads(path.read_text())["kernel_pid"] == os.getpid():
        raise RuntimeError(RESTART_MESSAGE)


def install_for_colab(source):
    source = Path(source).resolve()
    before = installed_versions()
    if any(name not in before for name in ("torch", "torchvision")):
        raise RuntimeError("Use a fresh Colab GPU runtime with preinstalled torch and torchvision")
    constraints = [f"{name}=={before[name]}" for name in TORCH_STACK if name in before]
    print("Keeping Colab torch stack:", ", ".join(constraints), flush=True)
    # Installed wheels already satisfy these exact constraints, including +cu tags.
    # If another requirement conflicts, pip must fail rather than replace this stack.
    with tempfile.TemporaryDirectory(prefix="xai_mpq_install_") as tmp:
        path = Path(tmp) / "torch_constraints.txt"
        path.write_text("\n".join(constraints) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed",
                        "-r", str(source / "requirements-colab.txt"), "-c", str(path)], check=True)
    after = installed_versions()
    changes = {name: {"before": before.get(name), "after": version}
               for name, version in after.items() if before.get(name) != version}
    if any(before.get(name) != after.get(name) for name in TORCH_STACK):
        raise RuntimeError("Torch stack unexpectedly changed; reset the runtime before proceeding")
    if changes:
        restart_marker().write_text(json.dumps({"kernel_pid": os.getpid(), "changes": changes}), encoding="utf-8")
    # Also catches rerunning setup in the same dirty kernel with no new pip changes.
    require_fresh_kernel()
    print("Dependencies ready. Proceed to configuration.", flush=True)
