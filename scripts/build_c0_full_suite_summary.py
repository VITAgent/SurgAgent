"""Build the C0 full-suite summary main table from eval_results/v0/no_tool/*.json.

Option A metrics:
    Tool Det.    macro-F1 (set), macro-averaged across 5 datasets
    Triplet Det. F1 (triplet-level set), CholecT50
    Tool Loc.    F1 @ IoU>=0.5, CholecT50
    Phase Rec.   accuracy, macro-averaged across 7 datasets
    Action Rec.  macro-F1, HeiChole
    CVS Ass.     mean_per_key_accuracy / mean_weighted_kappa, Cholec80-CVS
    Skill Ass.   overall_mae (lower is better) / mean_weighted_kappa,
                 macro-averaged across {skill, calot_skill, dissection_skill} on HeiChole
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


TOOL_DET_DATASETS = ["autolaparo", "cataracts", "cholect50", "grasp", "pitvis"]
PHASE_DATASETS = [
    "autolaparo", "cataract-101", "cholec80", "grasp",
    "heico", "multibypass140", "pitvis",
]
# Skill assessment is a single merged task (whole-procedure + phase-segment
# ratings pooled into one skill_assessment file); the old calot/dissection
# split tasks were merged in.
SKILL_TASKS = ["skill_assessment"]


MODEL_DISPLAY = {
    "gpt-4o-mini":                                    ("GPT-4o-mini", "Proprietary"),
    "claude-haiku-4-5-20251001":                      ("Claude-Haiku-4.5", "Proprietary"),
    "OpenGVLab/InternVL2_5-8B":                       ("InternVL2.5-8B", "<10B"),
    "Qwen/Qwen2.5-VL-7B-Instruct":                    ("Qwen2.5-VL-7B", "<10B"),
    "Qwen/Qwen3-VL-8B-Instruct":                      ("Qwen3-VL-8B", "<10B"),
    "Qwen/Qwen3-VL-8B-Thinking":                      ("Qwen3-VL-8B-Thinking", "<10B"),
    "mistralai/Pixtral-12B-2409":                     ("Pixtral-12B", "10-30B"),
    "OpenGVLab/InternVL3-14B":                        ("InternVL3-14B", "10-30B"),
    "OpenGVLab/InternVL2_5-26B":                      ("InternVL2.5-26B", "10-30B"),
    "google/gemma-3-27b-it":                          ("Gemma3-27B", "10-30B"),
    "Qwen/Qwen2.5-VL-32B-Instruct":                   ("Qwen2.5-VL-32B", ">30B"),
    "Qwen/Qwen3-VL-32B-Instruct":                     ("Qwen3-VL-32B", ">30B"),
    "Qwen/Qwen3-VL-32B-Thinking":                     ("Qwen3-VL-32B-Thinking", ">30B"),
    "Qwen/Qwen2.5-VL-72B-Instruct":                   ("Qwen2.5-VL-72B", ">30B"),
    "OpenGVLab/InternVL2_5-78B":                      ("InternVL2.5-78B", ">30B"),
    "FreedomIntelligence/HuatuoGPT-Vision-34B-hf":    ("HuatuoGPT-Vision-34B", "Medical"),
    "lingshu-medical-mllm/Lingshu-32B":               ("Lingshu-32B", "Medical"),
    "google/medgemma-27b-it":                         ("MedGemma-27B", "Medical"),
}

GROUP_ORDER = ["Proprietary", "<10B", "10-30B", ">30B", "Medical"]
GROUP_LABEL = {
    "Proprietary": r"Proprietary",
    "<10B":        r"Open-source ($<$10B)",
    "10-30B":      r"Open-source (10--30B)",
    ">30B":        r"Open-source ($>$30B)",
    "Medical":     r"Medical-domain",
}


def load_per_model(eval_root: Path) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """model -> dataset -> task -> metrics."""
    out: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for fp in sorted(eval_root.glob("*_eval.json")):
        with fp.open() as f:
            d = json.load(f)
        model_keys = [
            k for k in d
            if k not in ("episodic_jsonl", "overall", "benchmark_config", "agent_config", "env_config")
        ]
        if not model_keys:
            continue
        model = model_keys[0]
        for ds, ds_meta in d[model].get("datasets", {}).items():
            for tname, tdata in ds_meta.get("tasks", {}).items():
                out[model][ds][tname] = tdata.get("metrics", {})
    return out


def axis_values(data: dict[str, dict[str, dict[str, Any]]]) -> dict[str, float | None]:
    """Compute the 9 axis numbers (per-axis, possibly two metrics)."""
    res: dict[str, float | None] = {}

    # Tool Det (macro-F1 over 5 datasets)
    f1s = [
        data.get(ds, {}).get("tool_detection", {}).get("macro_f1")
        for ds in TOOL_DET_DATASETS
    ]
    f1s = [v for v in f1s if v is not None]
    res["tool_det_f1"] = statistics.mean(f1s) if f1s else None

    # Triplet Det (CholecT50, triplet-level macro-F1)
    res["triplet_f1"] = data.get("cholect50", {}).get("triplet_detection", {}).get("macro_f1")

    # Tool Loc (CholecT50, F1@0.5)
    res["tool_loc_f1"] = data.get("cholect50", {}).get("tool_localization", {}).get("f1@0.5")

    # Phase Rec (accuracy macro over 7 datasets)
    accs = [
        data.get(ds, {}).get("phase_recognition", {}).get("accuracy")
        for ds in PHASE_DATASETS
    ]
    accs = [v for v in accs if v is not None]
    res["phase_acc"] = statistics.mean(accs) if accs else None

    # Action Rec (HeiChole, macro-F1)
    res["action_f1"] = data.get("heichole", {}).get("action_recognition", {}).get("macro_f1")

    # CVS Ass (mean_per_key_accuracy / mean_weighted_kappa)
    cvs = data.get("cholec80-CVS", {}).get("cvs_assessment", {})
    res["cvs_acc"] = cvs.get("mean_per_key_accuracy")
    res["cvs_kappa"] = cvs.get("mean_weighted_kappa")

    # Skill Ass (heichole, mean across 3 sub-tasks)
    maes, kappas = [], []
    for t in SKILL_TASKS:
        m = data.get("heichole", {}).get(t, {})
        if "overall_mae" in m:
            maes.append(m["overall_mae"])
        if "mean_weighted_kappa" in m:
            kappas.append(m["mean_weighted_kappa"])
    res["skill_mae"] = statistics.mean(maes) if maes else None
    res["skill_kappa"] = statistics.mean(kappas) if kappas else None

    return res


# Direction per ranking-key: True = higher is better, False = lower is better.
RANK_KEYS: list[tuple[str, bool]] = [
    ("tool_det_f1", True),
    ("triplet_f1",  True),
    ("tool_loc_f1", True),
    ("phase_acc",   True),
    ("action_f1",   True),
    ("cvs_kappa",   True),
    ("skill_kappa", True),
]


def rank_models(values: dict[str, dict[str, float | None]]) -> dict[str, float | None]:
    """Average column-rank across the 7 ranking keys (lower rank = better).

    A model with zero ranked-axis values (e.g. the Claude-Haiku placeholder
    row) is excluded from ranking; it gets ``None`` so the LaTeX renders ``--``.
    """
    eligible = {
        m for m, v in values.items()
        if any(v[k] is not None for k, _ in RANK_KEYS)
    }
    n = len(eligible)
    ranks: dict[str, list[float]] = {m: [] for m in eligible}
    for key, higher_better in RANK_KEYS:
        col = [(m, values[m][key]) for m in eligible if values[m][key] is not None]
        if not col:
            continue
        col.sort(key=lambda x: x[1], reverse=higher_better)
        rank_acc: list[tuple[str, float]] = []
        i = 0
        while i < len(col):
            j = i
            while j + 1 < len(col) and col[j + 1][1] == col[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                rank_acc.append((col[k][0], avg_rank))
            i = j + 1
        for m, r in rank_acc:
            ranks[m].append(r)
        # Eligible models missing this column get the worst (n+1) rank.
        present = {m for m, _ in col}
        for m in eligible:
            if m not in present:
                ranks[m].append(n + 1)
    mean_rank: dict[str, float | None] = {
        m: round(statistics.mean(rs), 1) if rs else None
        for m, rs in ranks.items()
    }
    for m in values:
        mean_rank.setdefault(m, None)
    return mean_rank


def fmt(v: float | None, scale: float = 100.0, decimals: int = 1) -> str:
    if v is None:
        return "--"
    return f"{v * scale:.{decimals}f}"


def fmt_rank(v: float | None) -> str:
    return f"{v:.1f}" if v is not None else "--"


def best_two(col: list[tuple[str, float | None]], higher_better: bool) -> tuple[str | None, str | None]:
    """Return (best_model, second_best_model). Ties broken by ordering of input."""
    valid = [(m, v) for m, v in col if v is not None]
    if not valid:
        return None, None
    valid.sort(key=lambda x: x[1], reverse=higher_better)
    best = valid[0][0]
    second = None
    if len(valid) >= 2 and valid[1][1] != valid[0][1]:
        second = valid[1][0]
    elif len(valid) >= 2:
        second = valid[1][0]  # tie at top: second model in tie still gets underline
    return best, second


def emph(num_str: str, role: str | None) -> str:
    if role == "best":
        return r"\textbf{" + num_str + "}"
    if role == "second":
        return r"\underline{" + num_str + "}"
    return num_str


def build_table(eval_root: Path) -> str:
    per_model = load_per_model(eval_root)
    all_models = list(MODEL_DISPLAY.keys())  # canonical order
    values: dict[str, dict[str, float | None]] = {}
    for m in all_models:
        values[m] = axis_values(per_model.get(m, {}))

    # Determine best / second for each numeric column we display.
    # Display columns and their direction:
    display_cols: list[tuple[str, bool]] = [
        ("tool_det_f1", True),
        ("triplet_f1",  True),
        ("tool_loc_f1", True),
        ("phase_acc",   True),
        ("action_f1",   True),
        ("cvs_acc",     True),
        ("cvs_kappa",   True),
        ("skill_mae",   False),  # lower-better
        ("skill_kappa", True),
    ]
    role: dict[tuple[str, str], str] = {}
    for key, hb in display_cols:
        col = [(m, values[m][key]) for m in all_models]
        b, s = best_two(col, hb)
        if b is not None:
            role[(b, key)] = "best"
        if s is not None and s != b:
            role[(s, key)] = "second"

    # Mean rank (rank only on RANK_KEYS)
    mean_rank = rank_models(values)
    rk_col = [(m, mean_rank[m]) for m in all_models]
    rk_b, rk_s = best_two(rk_col, higher_better=False)
    if rk_b is not None:
        role[(rk_b, "rank")] = "best"
    if rk_s is not None and rk_s != rk_b:
        role[(rk_s, "rank")] = "second"

    def cell(m: str, key: str, fmt_args: dict[str, Any]) -> str:
        return emph(fmt(values[m][key], **fmt_args), role.get((m, key)))

    # Build LaTeX rows.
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
                cell(m, "tool_det_f1", {}),
                cell(m, "triplet_f1",  {}),
                cell(m, "tool_loc_f1", {}),
                cell(m, "phase_acc",   {}),
                cell(m, "action_f1",   {}),
                # CVS: Acc / kappa
                cell(m, "cvs_acc", {}) + "/" + cell(m, "cvs_kappa", {}),
                # Skill: MAE / kappa  (MAE is on 0..4 scale, scale=1.0 to keep raw)
                cell(m, "skill_mae", {"scale": 1.0, "decimals": 2}) + "/" + cell(m, "skill_kappa", {}),
                emph(fmt_rank(mean_rank[m]), role.get((m, "rank"))),
            ]
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", default="eval_results/v0/no_tool", type=Path)
    parser.add_argument("--show-raw", action="store_true",
                        help="Print per-model raw axis values for debugging")
    args = parser.parse_args()

    if args.show_raw:
        per_model = load_per_model(args.eval_root)
        for m in MODEL_DISPLAY:
            v = axis_values(per_model.get(m, {}))
            disp, _ = MODEL_DISPLAY[m]
            print(f"{disp:24s}  " + "  ".join(
                f"{k}={'--' if v[k] is None else f'{v[k]:.4f}'}"
                for k in ("tool_det_f1","triplet_f1","tool_loc_f1","phase_acc",
                          "action_f1","cvs_acc","cvs_kappa","skill_mae","skill_kappa")
            ))
        return

    print(build_table(args.eval_root))


if __name__ == "__main__":
    main()
