"""Build C0 full-suite table with red/green shading vs the Random baseline.

Color rules:
  * White  : value equals (or unmeasured against) random baseline
  * Green  : strictly better than random, intensity ~ |delta|/col_max_abs_delta
  * Red    : strictly worse than random, same scaling

Per-column normalization keeps the gradient meaningful across columns with
different value ranges (e.g. Triplet 1-5% vs Phase 14-30%).

Skill MAE is lower-is-better, so its delta is computed as
``delta = random_mae - model_mae`` so positive=better=green.

Paired cells (CVS Acc./kappa, Skill MAE/kappa) take a single shading derived
from the kappa delta — kappa is the agreement-corrected metric and matches the
ranking key. Rank column is left uncolored.

Statistical-baseline rows (Random, Majority) are not shaded; they are the reference.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.evaluator import dispatch_task_metrics            # noqa: E402
from scripts.build_c0_baselines import (                          # noqa: E402
    RANDOM_SEEDS,
    TASK_DATASETS,
    gen_majority,
    gen_random,
    load_gts,
)
from scripts.recompute_no_tool_class import (                     # noqa: E402
    OUT_PATH as RECOMPUTED_MACRO_F1_PATH,
)


def _load_recomputed_model_macro_f1() -> dict:
    """Sentinel-aware metrics for episodic JSONLs that pre-date the in-pipeline
    sentinel update; future eval CSVs/JSONs are correct directly."""
    if not RECOMPUTED_MACRO_F1_PATH.exists():
        return {}
    with RECOMPUTED_MACRO_F1_PATH.open() as f:
        return json.load(f)
from scripts.build_c0_full_suite_summary import (                 # noqa: E402
    GROUP_LABEL,
    GROUP_ORDER,
    MODEL_DISPLAY,
    axis_values,
    best_two,
    emph,
    fmt,
    fmt_rank,
    load_per_model,
    rank_models,
)


# Display columns: (axis_key, higher_is_better, color_key_or_None_to_skip)
# color_key is the key used for shading (None = no shading on that column).
DISPLAY_COLS: list[tuple[str, bool]] = [
    ("tool_det_f1", True),
    ("triplet_f1",  True),
    ("tool_loc_f1", True),
    ("phase_acc",   True),
    ("action_f1",   True),
    ("cvs_acc",     True),
    ("cvs_kappa",   True),
    ("skill_mae",   False),
    ("skill_kappa", True),
]

# Which key drives shading for each LaTeX-cell column.
# (Single-value cells use their own key; paired cells use kappa.)
CELL_SHADE_KEY: dict[str, str] = {
    "tool_det_f1": "tool_det_f1",
    "triplet_f1":  "triplet_f1",
    "tool_loc_f1": "tool_loc_f1",
    "phase_acc":   "phase_acc",
    "action_f1":   "action_f1",
    # paired cells → drive both halves with kappa
    "cvs_pair":    "cvs_kappa",
    "skill_pair":  "skill_kappa",
}


# ---------------------------------------------------------------------------
# Baseline computation (mirrors build_c0_baselines.main but returns dicts)
# ---------------------------------------------------------------------------

def _avg(vals: list[float | None]) -> float | None:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def compute_baseline_axes() -> dict[str, dict[str, float | None]]:
    """Random axis values are averaged across RANDOM_SEEDS to suppress
    Monte-Carlo noise on small-sample axes (notably skill, n=12 per sub-task).
    ``dispatch_task_metrics`` applies the ``<no_label>`` sentinel internally
    for label-set tasks, so no wrapper is needed here."""
    # ----- random: per-seed axis_values, then average key-by-key -------------
    per_seed_axes: list[dict[str, float | None]] = []
    for seed in RANDOM_SEEDS:
        rng = random.Random(seed)
        per_seed_data: dict[str, dict[str, dict]] = defaultdict(dict)
        for task, datasets in TASK_DATASETS.items():
            for ds in datasets:
                gts = load_gts(ds, task)
                if not gts:
                    continue
                per_seed_data[ds][task] = dispatch_task_metrics(task, gen_random(task, gts, rng), gts)
        per_seed_axes.append(axis_values({ds: dict(t) for ds, t in per_seed_data.items()}))
    random_axes: dict[str, float | None] = {
        k: _avg([s[k] for s in per_seed_axes])
        for k in per_seed_axes[0]
    }

    # ----- majority: deterministic, single pass ------------------------------
    maj_data: dict[str, dict[str, dict]] = defaultdict(dict)
    for task, datasets in TASK_DATASETS.items():
        for ds in datasets:
            gts = load_gts(ds, task)
            if not gts:
                continue
            maj_data[ds][task] = dispatch_task_metrics(task, gen_majority(task, gts), gts)
    majority_axes = axis_values({ds: dict(t) for ds, t in maj_data.items()})

    return {"random": random_axes, "majority": majority_axes}


def _override_model_macro_f1(per_model: dict) -> dict:
    """Replace macro_f1 in per-model metrics with the sentinel-recomputed values
    (see scripts/recompute_no_tool_class.py).

    ``per_model`` shape: ``{model_key: {dataset: {task: metrics_dict}}}``.
    Modifies a deep copy and returns it.
    """
    recomputed = _load_recomputed_model_macro_f1()
    if not recomputed:
        return per_model
    out = {m: {d: dict(t) for d, t in dd.items()} for m, dd in per_model.items()}
    for model_key, ds_map in recomputed.items():
        if model_key not in out:
            continue
        for ds, task_map in ds_map.items():
            if ds not in out[model_key]:
                continue
            for task, payload in task_map.items():
                if task not in out[model_key][ds]:
                    continue
                m = dict(out[model_key][ds][task])
                m["macro_f1"] = payload["macro_f1"]
                out[model_key][ds][task] = m
    return out


# ---------------------------------------------------------------------------
# Color logic
# ---------------------------------------------------------------------------

# Intensity exponent < 1 makes small deltas more visible while keeping large
# deltas saturated; 0.6-0.7 is a good range for paper-quality shading.
COLOR_GAMMA = 0.65

# Endpoint colors (light, so text stays readable). Tweak here for taste.
GREEN_END = (190, 230, 190)   # better than random (saturated end)
RED_END   = (245, 200, 200)   # worse than random (saturated end)
WHITE     = (255, 255, 255)


def _mix(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(c0[i] + t * (c1[i] - c0[i]))) for i in range(3))  # type: ignore[return-value]


def color_hex(delta: float | None, col_max_abs: float) -> str | None:
    """Return a hex color (no '#') for the given delta, or None for white."""
    if delta is None or col_max_abs <= 0 or delta == 0:
        return None
    intensity = min(1.0, abs(delta) / col_max_abs) ** COLOR_GAMMA
    rgb = _mix(WHITE, GREEN_END if delta > 0 else RED_END, intensity)
    return "{:02X}{:02X}{:02X}".format(*rgb)


# ---------------------------------------------------------------------------
# Table builder
# ---------------------------------------------------------------------------

def build_table(eval_root: Path) -> str:
    per_model = _override_model_macro_f1(load_per_model(eval_root))
    baselines = compute_baseline_axes()
    random_v  = baselines["random"]
    majority_v = baselines["majority"]

    all_models = list(MODEL_DISPLAY.keys())
    values = {m: axis_values(per_model.get(m, {})) for m in all_models}

    # ------- compute delta-from-random per (model, axis_key) -----------------
    deltas: dict[tuple[str, str], float] = {}
    for key, hb in DISPLAY_COLS:
        rnd = random_v.get(key)
        if rnd is None:
            continue
        for m in all_models:
            v = values[m].get(key)
            if v is None:
                continue
            d = (v - rnd) if hb else (rnd - v)
            deltas[(m, key)] = d

    col_max_abs: dict[str, float] = {}
    for key, _hb in DISPLAY_COLS:
        ds = [abs(deltas[(m, key)]) for m in all_models if (m, key) in deltas]
        col_max_abs[key] = max(ds) if ds else 0.0

    # ------- best/second among models (baselines excluded) -------------------
    role: dict[tuple[str, str], str] = {}
    for key, hb in DISPLAY_COLS:
        col = [(m, values[m].get(key)) for m in all_models]
        b, s = best_two(col, hb)
        if b is not None:
            role[(b, key)] = "best"
        if s is not None and s != b:
            role[(s, key)] = "second"
    mean_rank = rank_models(values)
    rk_col = [(m, mean_rank[m]) for m in all_models]
    rk_b, rk_s = best_two(rk_col, higher_better=False)
    if rk_b is not None:
        role[(rk_b, "rank")] = "best"
    if rk_s is not None and rk_s != rk_b:
        role[(rk_s, "rank")] = "second"

    # ------- helpers ---------------------------------------------------------
    def shade_prefix(model: str, color_key: str) -> str:
        c = color_hex(deltas.get((model, color_key)), col_max_abs.get(color_key, 0.0))
        return f"\\cellcolor[HTML]{{{c}}} " if c else ""

    def cell(model: str, axis_key: str, fmt_args: dict, color_key: str | None) -> str:
        s = emph(fmt(values[model].get(axis_key), **fmt_args), role.get((model, axis_key)))
        if color_key is not None:
            s = shade_prefix(model, color_key) + s
        return s

    def paired_cell(model: str, k1: str, k2: str, fmt1: dict, fmt2: dict, color_key: str) -> str:
        s1 = emph(fmt(values[model].get(k1), **fmt1), role.get((model, k1)))
        s2 = emph(fmt(values[model].get(k2), **fmt2), role.get((model, k2)))
        return shade_prefix(model, color_key) + f"{s1}/{s2}"

    # ------- build rows ------------------------------------------------------
    lines: list[str] = []

    for grp in GROUP_ORDER:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{9}{@{}l}{\textit{" + GROUP_LABEL[grp] + r"}}\\")
        lines.append(r"\cmidrule{1-9}")
        for m in all_models:
            disp, g = MODEL_DISPLAY[m]
            if g != grp:
                continue
            cells = [
                disp,
                cell(m, "tool_det_f1", {}, "tool_det_f1"),
                cell(m, "triplet_f1",  {}, "triplet_f1"),
                cell(m, "tool_loc_f1", {}, "tool_loc_f1"),
                cell(m, "phase_acc",   {}, "phase_acc"),
                cell(m, "action_f1",   {}, "action_f1"),
                paired_cell(m, "cvs_acc",   "cvs_kappa",  {}, {},                "cvs_kappa"),
                paired_cell(m, "skill_mae", "skill_kappa",
                            {"scale": 1.0, "decimals": 2}, {},                   "skill_kappa"),
                emph(fmt_rank(mean_rank[m]), role.get((m, "rank"))),
            ]
            lines.append(" & ".join(cells) + r" \\")

    # Statistical baseline group (uncolored: they are the reference)
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{@{}l}{\textit{Statistical Baseline}}\\")
    lines.append(r"\cmidrule{1-9}")
    for name, disp in (("random", "Random"), ("majority", "Majority")):
        v = baselines[name]
        cells = [
            disp,
            fmt(v["tool_det_f1"]),
            fmt(v["triplet_f1"]),
            fmt(v["tool_loc_f1"]),
            fmt(v["phase_acc"]),
            fmt(v["action_f1"]),
            fmt(v["cvs_acc"]) + "/" + fmt(v["cvs_kappa"]),
            fmt(v["skill_mae"], scale=1.0, decimals=2) + "/" + fmt(v["skill_kappa"]),
            "--",
        ]
        lines.append(" & ".join(cells) + r" \\")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", default="eval_results/v0/no_tool", type=Path)
    args = parser.parse_args()
    print(build_table(args.eval_root))


if __name__ == "__main__":
    main()
