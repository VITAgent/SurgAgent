"""Fill the C0 vs C2 hard-set comparison tables from existing eval CSVs.

Reads:
  - eval_results_hard/v0/no_tool/<slug>_<ds>_test_eval.csv  (C0 hard)
  - eval_results_hard/v0/c2/<slug>_<ds>_test_eval.csv       (C2 hard)

Missing CSVs leave the cell empty. Skill tasks (heichole) are macro-averaged
across the three sub-rubrics: skill_assessment, calot_skill_assessment,
dissection_skill_assessment.

Outputs LaTeX rows (no full table chrome — copy-paste into the templates).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HARD = ROOT / "eval_results_hard" / "v0"

MODELS: list[tuple[str, str, str]] = [
    ("gpt_4o_mini",                   "GPT-4o-mini",            "prop"),
    ("claude_haiku_4_5",              "Claude-Haiku-4.5",       "prop"),
    ("internvl2_5_8b",                "InternVL2.5-8B",         "small"),
    ("qwen2_5_vl_7b_instruct",        "Qwen2.5-VL-7B",          "small"),
    ("qwen3_vl_8b_instruct",          "Qwen3-VL-8B",            "small"),
    ("qwen3_vl_8b_instruct_thinking", "Qwen3-VL-8B-Thinking",   "small"),
    ("pixtral_12b_2409",              "Pixtral-12B",            "mid"),
    ("internvl3_14b",                 "InternVL3-14B",          "mid"),
    ("internvl2_5_26b",               "InternVL2.5-26B",        "mid"),
    ("gemma_3_27b_it",                "Gemma3-27B",             "mid"),
    ("qwen2_5_vl_32b_instruct",       "Qwen2.5-VL-32B",         "large"),
    ("qwen3_vl_32b_instruct",         "Qwen3-VL-32B",           "large"),
    ("qwen2_5_vl_72b_instruct",       "Qwen2.5-VL-72B",         "large"),
    ("internvl2_5_78b",               "InternVL2.5-78B",        "large"),
    ("lingshu_32b",                   "Lingshu-32B",            "med"),
    ("medgemma_27b_it",               "MedGemma-27B",           "med"),
]
GROUP_ORDER = ["prop", "small", "mid", "large", "med"]
GROUP_LABEL = {
    "prop":  r"\textit{Proprietary}",
    "small": r"\textit{Open-source ($<$10B)}",
    "mid":   r"\textit{Open-source (10--30B)}",
    "large": r"\textit{Open-source ($>$30B)}",
    "med":   r"\textit{Medical-domain}",
}


def cell(condition: str, slug: str, dataset: str, task: str, metric: str) -> float | None:
    """condition ∈ {'no_tool','c2'} (subdir name); returns metric value or None."""
    f = HARD / condition / f"{slug}_{dataset}_test_eval.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    sub = df[df.task == task]
    if sub.empty or metric not in df.columns:
        return None
    v = sub.iloc[0][metric]
    return None if pd.isna(v) else float(v)


def fmt(v: float | None, scale: float = 100.0, decimals: int = 1) -> str:
    if v is None:
        return ""
    return f"{v * scale:.{decimals}f}"


def fmt_pair(mae: float | None, kappa: float | None) -> str:
    if mae is None and kappa is None:
        return ""
    return f"{fmt(mae, scale=1.0, decimals=2)}/{fmt(kappa)}"


def macro_avg_skill(condition: str, slug: str, metric: str) -> float | None:
    """Macro-average ``metric`` across the 3 skill sub-rubrics on heichole."""
    subs = ["skill_assessment", "calot_skill_assessment", "dissection_skill_assessment"]
    vals = [cell(condition, slug, "heichole", t, metric) for t in subs]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------------------
# Per-table row generators
# ---------------------------------------------------------------------------

TOOL_DET_DS = ["cholect50", "pitvis", "cataracts", "autolaparo", "grasp"]
PHASE_DS    = ["cataract-101", "cholec80", "autolaparo", "grasp", "heico", "pitvis", "multibypass140"]


def row_tool_det(slug: str, name: str) -> str:
    cells = [name]
    for ds in TOOL_DET_DS:
        for cond in ("no_tool", "c2"):
            cells.append(fmt(cell(cond, slug, ds, "tool_detection", "macro_f1")))
    return " & ".join(cells) + r" \\"


def row_triplet(slug: str, name: str) -> str:
    cells = [name]
    for col in ("macro_f1", "instrument_macro_f1", "verb_macro_f1", "target_macro_f1"):
        for cond in ("no_tool", "c2"):
            cells.append(fmt(cell(cond, slug, "cholect50", "triplet_detection", col)))
    return " & ".join(cells) + r" \\"


def row_phase(slug: str, name: str) -> str:
    cells = [name]
    for ds in PHASE_DS:
        for cond in ("no_tool", "c2"):
            cells.append(fmt(cell(cond, slug, ds, "phase_recognition", "accuracy")))
    return " & ".join(cells) + r" \\"


def row_cvs(slug: str, name: str) -> str:
    cells = [name]
    for col in ("mean_per_key_accuracy", "mean_weighted_kappa"):
        for cond in ("no_tool", "c2"):
            cells.append(fmt(cell(cond, slug, "cholec80-CVS", "cvs_assessment", col)))
    return " & ".join(cells) + r" \\"


def row_skill(slug: str, name: str) -> str:
    cells = [name]
    for cond in ("no_tool", "c2"):
        mae = macro_avg_skill(cond, slug, "overall_mae")
        kap = macro_avg_skill(cond, slug, "mean_weighted_kappa")
        cells.append(fmt_pair(mae, kap))
    return " & ".join(cells) + r" \\"


def row_tool_loc(slug: str, name: str) -> str:
    cells = [name]
    for col in ("f1@0.5", "miou", "precision@0.5", "recall@0.5"):
        for cond in ("no_tool", "c2"):
            cells.append(fmt(cell(cond, slug, "cholect50", "tool_localization", col)))
    return " & ".join(cells) + r" \\"


def row_action(slug: str, name: str) -> str:
    cells = [name]
    for col in ("macro_f1", "precision", "recall", "accuracy"):
        for cond in ("no_tool", "c2"):
            cells.append(fmt(cell(cond, slug, "heichole", "action_recognition", col)))
    return " & ".join(cells) + r" \\"


def emit(title: str, row_fn) -> None:
    print(f"%% {title}")
    for grp in GROUP_ORDER:
        print(f"%% --- {GROUP_LABEL[grp]} ---")
        for slug, name, g in MODELS:
            if g != grp:
                continue
            print(row_fn(slug, name))
        print()


def main():
    emit("Table 1 — Tool Detection", row_tool_det)
    emit("Table 2 — Triplet Detection", row_triplet)
    emit("Table 3 — Phase Recognition", row_phase)
    emit("Table 4 — CVS Assessment", row_cvs)
    emit("Table 5 — Skill (macro-avg over 3 sub-rubrics)", row_skill)
    emit("Table 6 — Tool Localization", row_tool_loc)
    emit("Table 7 — Action Recognition", row_action)


if __name__ == "__main__":
    main()
