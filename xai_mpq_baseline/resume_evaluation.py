"""Hot-load the evaluation-only fix into an existing Colab exp object.

No restart, Experiment.__init__, training, profiling or re-allocation. Keep the
original source manifest; separately record exactly which evaluation files changed.
"""
import importlib
from pathlib import Path


def resume(exp=None, output_dir=None):
    import xai_mpq.explanations as explanations
    import xai_mpq.experiment as experiment
    from xai_mpq.utils import fingerprint, load_json, save_json, sha256_file

    if exp is None:
        if output_dir is None:
            raise ValueError("Pass the existing exp, or output_dir of the completed frozen run")
        root = Path(output_dir)
    else:
        root = exp.cfg.root
    original = load_json(root / "source_manifest.json")
    source = Path(experiment.__file__).parent
    current = {p.name: sha256_file(p) for p in source.glob("*.py")}
    changed = {name for name in set(original) | set(current) if original.get(name) != current.get(name)}
    if not changed <= {"explanations.py", "experiment.py"}:
        raise RuntimeError(f"Resume patch must be evaluation-only; other source files differ: {sorted(changed)}")
    frozen = load_json(root / "frozen_evaluation.json")
    if exp is None:
        # Only recover evaluation from an already completed training stage.
        if not (root / "training_complete.json").exists() or not (root / "fp32_best.pt").exists():
            raise RuntimeError("Cannot resume evaluation without a completed FP32 checkpoint")
        from xai_mpq.config import Config
        from xai_mpq.data import prepare_data
        from xai_mpq.utils import seed_all
        cfg = Config(**load_json(root / "config.json"))
        exp = experiment.Experiment.__new__(experiment.Experiment)
        exp.cfg, exp.model = cfg, None
        seed_all(cfg.seed)
        exp.datasets, exp.manifest = prepare_data(cfg)
        exp.train()  # existing training_complete.json prevents retraining
    if frozen["checkpoint_sha256"] != exp.checkpoint_sha:
        raise RuntimeError("Fixed checkpoint differs from frozen evaluation")
    if fingerprint(load_json(root / "config.json")) != fingerprint(exp.cfg.to_dict()):
        raise RuntimeError("Configuration differs from saved run")
    patch_record = {"changed_files": sorted(changed), "original_source_hashes": original,
                    "evaluation_source_hashes": current, "checkpoint_sha256": exp.checkpoint_sha,
                    "scope": "Quantus per-image degeneracy guard; refresh only Quantus subset in completed branches",
                    "original_training_profiling_and_plans_preserved": True}
    save_json(root / "evaluation_resume_patch.json", patch_record)
    importlib.invalidate_caches()
    importlib.reload(explanations)
    experiment = importlib.reload(experiment)
    # Existing model, dataset, calibration, plans and cfg remain in exp.__dict__.
    exp.__class__ = experiment.Experiment
    print("Evaluation patch loaded. Reusing fixed FP32 checkpoint and completed branches.", flush=True)
    return exp.evaluate()
