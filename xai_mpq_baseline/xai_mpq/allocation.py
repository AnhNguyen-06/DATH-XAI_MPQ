import math
import time

import numpy as np
import pulp

from .quantization import estimated_bytes


def solve_ilp(costs, spec, budget_bytes):
    """Multiple-choice knapsack: exactly one choice/layer; verify solver status/budget."""
    if set(costs) != set(spec["weights"]):
        raise ValueError("Costs and storage layers differ")
    minimum = spec["fixed_bytes"] + sum(math.ceil(spec["weights"][k] * min(v) / 8) for k, v in costs.items())
    if budget_bytes < minimum:
        return {"status": "infeasible", "minimum_bytes": minimum, "budget_bytes": budget_bytes}
    problem = pulp.LpProblem("mixed_precision", pulp.LpMinimize)
    choices = {(name, bit): pulp.LpVariable(f"x_{i}_{bit}", cat="Binary")
               for i, (name, opts) in enumerate(costs.items()) for bit in opts}
    maximum = max(float(v) for opts in costs.values() for v in opts.values())
    scale = maximum if maximum > 0 else 1.
    problem += pulp.lpSum(choices[k, b] * costs[k][b] / scale for k, b in choices)
    for name, opts in costs.items():
        problem += pulp.lpSum(choices[name, bit] for bit in opts) == 1
    problem += pulp.lpSum(choices[k, b] * math.ceil(spec["weights"][k] * b / 8)
                          for k, b in choices) <= budget_bytes - spec["fixed_bytes"]
    started = time.perf_counter()
    problem.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=120, threads=1, gapRel=0))
    status = pulp.LpStatus[problem.status]
    if status != "Optimal":
        raise RuntimeError(f"ILP status {status}; no optimality claim permitted")
    plan = {}
    for name, opts in costs.items():
        selected = [b for b in opts if pulp.value(choices[name, b]) > .5]
        if len(selected) != 1:
            raise RuntimeError("Invalid ILP solution")
        plan[name] = selected[0]
    size = estimated_bytes(spec, plan)
    if size > budget_bytes:
        raise RuntimeError("Returned ILP solution violates byte budget")
    return {"status": "optimal", "plan": plan, "estimated_bytes": size,
            "budget_bytes": budget_bytes, "seconds": time.perf_counter() - started,
            "optimality_scope": "additive single-layer surrogate, not true joint accuracy/XAI"}


def lampq_native(profile, gamma4=.01, gamma16=-.005):
    """Paper equations (3),(4); C16 denominator is SQNR16 (not SQNR8)."""
    total = sum(v["numel"] for v in profile["layers"].values())
    plan, scores = {}, {}
    for name, layer in profile["layers"].items():
        q = layer["choices"]
        s4, s8, s16 = (q[str(b)]["sqnr_db"] for b in (4, 8, 16))
        if abs(s8) < 1e-12 or abs(s16) < 1e-12:
            raise ValueError(f"Undefined LAMP-Q ratio at {name}; inspect raw SQNR")
        factor = ((total - layer["numel"]) / total) ** 4
        c4 = (s8 - s4) / s8 * factor
        c16 = (s8 - s16) / s16 * factor
        plan[name] = 16 if c16 < gamma16 else (4 if c4 < gamma4 else 8)
        scores[name] = {"C4": c4, "C16": c16}
    return {"status": "threshold_rule", "plan": plan, "scores": scores,
            "gamma4": gamma4, "gamma16": gamma16,
            "label": "LAMP-Q paper bitspace/rule; timm + shared input-A8 simulator adaptation"}


def normalized(values):
    values = np.asarray(values, dtype=float)
    lo, hi = values.min(), values.max()
    return (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)


def make_plans(profile, spec, cfg):
    layers = profile["layers"]
    plans = {"fp32": {"status": "reference", "plan": None}}
    for bit in (2, 4, 8):
        plan = {k: bit for k in layers}
        plans[f"uniform_w{bit}a8"] = {"status": "uniform", "plan": plan,
                                               "estimated_bytes": estimated_bytes(spec, plan)}
    plans["lampq_native_w4_8_16a8"] = lampq_native(profile)
    plans["lampq_native_w4_8_16a8"]["estimated_bytes"] = estimated_bytes(spec, plans["lampq_native_w4_8_16a8"]["plan"])
    keys = [(k, b) for k in layers for b in cfg.candidate_bits]
    # Normalize across all layer/bit entries once; identical accuracy costs in ablation.
    a = normalized([max(0., layers[k]["choices"][str(b)]["accuracy_drop"]) for k, b in keys])
    d = normalized([layers[k]["choices"][str(b)]["xai_drift"] for k, b in keys])
    families = {f: {k: {} for k in layers} for f in ("accuracy_only", "xai_aware")}
    for i, (k, b) in enumerate(keys):
        families["accuracy_only"][k][b] = float(a[i])
        families["xai_aware"][k][b] = float((1 - cfg.xai_weight) * a[i] + cfg.xai_weight * d[i])
    baseline_bytes = estimated_bytes(spec, {k: 8 for k in layers})
    for ratio in cfg.budget_ratios:
        budget = math.floor(baseline_bytes * ratio)
        for family, costs in families.items():
            plans[f"{family}_budget{ratio:.2f}"] = solve_ilp(costs, spec, budget)
    return plans
