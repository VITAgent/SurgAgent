"""Build combined C0/C1 hard-set LaTeX tables.

Reads eval CSVs from `eval_results_hard/v0/{no_tool,c1}/` and emits a single
LaTeX file with seven tables (one per task family), each merging the C0
(no-tool) and C1 (perceive) columns under a shared dataset header.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
C0_DIR = ROOT / "eval_results_hard" / "v0" / "no_tool"
C1_DIR = ROOT / "eval_results_hard" / "v0" / "c1"

# ---------- model registry ----------
# (slug, display name, group)
MODELS: list[tuple[str, str, str]] = [
    # Open-source <10B
    ("internvl2_5_8b",                 "InternVL2.5-8B",          "small"),
    ("qwen2_5_vl_7b_instruct",         "Qwen2.5-VL-7B",           "small"),
    ("qwen3_vl_8b_instruct",           "Qwen3-VL-8B",             "small"),
    ("qwen3_vl_8b_instruct_thinking",  "Qwen3-VL-8B-Thinking",    "small"),
    # Open-source 10-30B
    ("pixtral_12b_2409",               "Pixtral-12B",             "mid"),
    ("internvl3_14b",                  "InternVL3-14B",           "mid"),
    ("internvl2_5_26b",                "InternVL2.5-26B",         "mid"),
    ("gemma_3_27b_it",                 "Gemma3-27B",              "mid"),
    # Open-source >30B
    ("qwen2_5_vl_32b_instruct",        "Qwen2.5-VL-32B",          "large"),
    ("qwen3_vl_32b_instruct",          "Qwen3-VL-32B",            "large"),
    ("qwen2_5_vl_72b_instruct",        "Qwen2.5-VL-72B",          "large"),
    ("internvl2_5_78b",                "InternVL2.5-78B",         "large"),
    # Medical-domain
    ("lingshu_32b",                    "Lingshu-32B",             "med"),
    ("medgemma_27b_it",                "MedGemma-27B",            "med"),
]

GROUP_HEADERS = {
    "prop":   r"\textit{Proprietary}",
    "small":  r"\textit{Open-source ($<$10B)}",
    "mid":    r"\textit{Open-source (10--30B)}",
    "large":  r"\textit{Open-source ($>$30B)}",
    "med":    r"\textit{Medical-domain}",
}
GROUP_ORDER = ["prop", "small", "mid", "large", "med"]

PROPRIETARY = [
    ("gpt-4o-mini",       "GPT-4o-mini"),
    ("gpt-4o",            "GPT-4o"),
    ("gpt_5_nano",        "GPT-5-nano"),
    ("claude-haiku-4.5",  "Claude-Haiku-4.5"),
    ("claude-sonnet-4.6", "Claude-Sonnet-4.6"),
]


# ---------- data loading ----------
def load_setting(setting_dir: Path) -> pd.DataFrame:
    """Concatenate all per-(model,dataset) eval CSVs in one DataFrame."""
    frames = []
    for csv in sorted(setting_dir.glob("*_test_eval.csv")):
        # filename: <model_slug>_<dataset>_test_eval.csv
        stem = csv.stem.replace("_test_eval", "")
        # dataset is last token after final '_'
        slug, _, dataset = stem.rpartition("_")
        df = pd.read_csv(csv)
        df["_model_slug"] = slug
        df["_dataset_key"] = dataset
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No CSVs under {setting_dir}")
    return pd.concat(frames, ignore_index=True)


def lookup(df: pd.DataFrame, slug: str, dataset_key: str, task: str, metric: str):
    sub = df[(df["_model_slug"] == slug) & (df["_dataset_key"] == dataset_key) & (df["task"] == task)]
    if sub.empty or metric not in sub.columns:
        return None
    val = sub.iloc[0][metric]
    if pd.isna(val):
        return None
    return float(val)


def fmt(val: float | None, scale: float = 100.0, prec: int = 1) -> str:
    if val is None:
        return "--"
    return f"{val * scale:.{prec}f}"


# ---------- table emitters ----------
def emit_group_rows(rows: list[tuple[str, str, list[str]]], n_cols: int) -> str:
    """rows: list of (group, display_name, cells). Insert group headers between groups,
    each followed by a full-width \\cmidrule{1-N} divider to match the breakdown / summary
    table style."""
    out_lines = []
    last_group = None
    for grp, name, cells in rows:
        if grp != last_group:
            if last_group is not None:
                out_lines.append(r"\midrule")
            out_lines.append(rf"\multicolumn{{{n_cols}}}{{@{{}}l}}{{{GROUP_HEADERS[grp]}}}\\")
            out_lines.append(rf"\cmidrule{{1-{n_cols}}}")
            last_group = grp
        out_lines.append(" & ".join([name] + cells) + r" \\")
    return "\n".join(out_lines)


N_COND = 3  # C0, C1, C2 (C2 empty placeholder)


def build_paired_columns(datasets: list[tuple[str, str]], df0: pd.DataFrame, df1: pd.DataFrame,
                         task: str, metric: str, scale: float = 100.0, prec: int = 1) -> str:
    """One table: row per model, (C0,C1,C2) columns under each dataset header."""
    n_data = len(datasets)
    n_total = 1 + N_COND * n_data

    col_spec = "@{}l" + ("c" * N_COND) * n_data + "@{}"
    cmidrules = []
    for i in range(n_data):
        a = 2 + N_COND * i
        b = a + N_COND - 1
        cmidrules.append(rf"\cmidrule(lr){{{a}-{b}}}")
    cmidrule_str = " ".join(cmidrules)

    top = ["Model"] + [rf"\multicolumn{{{N_COND}}}{{c}}{{{disp}}}" for _, disp in datasets]
    top_row = " & ".join(top) + r" \\"
    sub = [""] + ["C0", "C1", "C2"] * n_data
    sub_row = " & ".join(sub) + r" \\"

    rows: list[tuple[str, str, list[str]]] = []
    for slug, name in PROPRIETARY:
        rows.append(("prop", name, ["" for _ in range(N_COND * n_data)]))
    for slug, name, grp in MODELS:
        cells = []
        for ds_key, _ in datasets:
            v0 = lookup(df0, slug, ds_key, task, metric)
            v1 = lookup(df1, slug, ds_key, task, metric)
            cells.append(fmt(v0, scale, prec))
            cells.append(fmt(v1, scale, prec))
            cells.append("")  # C2 placeholder
        rows.append((grp, name, cells))

    body = emit_group_rows(rows, n_total)
    return col_spec, top_row, sub_row, cmidrule_str, body


def build_metric_groups(metrics: list[tuple[str, str, str]], df0: pd.DataFrame, df1: pd.DataFrame,
                        dataset_key: str, task: str, scale: float = 100.0, prec: int = 1,
                        per_metric: dict[str, tuple[float, int]] | None = None) -> str:
    """Single-dataset table; (C0,C1,C2) columns under each metric label."""
    per_metric = per_metric or {}
    n_m = len(metrics)
    n_total = 1 + N_COND * n_m
    col_spec = "@{}l" + ("c" * N_COND) * n_m + "@{}"

    cmidrules = []
    for i in range(n_m):
        a = 2 + N_COND * i
        b = a + N_COND - 1
        cmidrules.append(rf"\cmidrule(lr){{{a}-{b}}}")
    cmidrule_str = " ".join(cmidrules)

    top = ["Model"] + [rf"\multicolumn{{{N_COND}}}{{c}}{{{label}}}" for _, _, label in metrics]
    top_row = " & ".join(top) + r" \\"
    sub = [""] + ["C0", "C1", "C2"] * n_m
    sub_row = " & ".join(sub) + r" \\"

    rows: list[tuple[str, str, list[str]]] = []
    for slug, name in PROPRIETARY:
        rows.append(("prop", name, ["" for _ in range(N_COND * n_m)]))
    for slug, name, grp in MODELS:
        cells = []
        for sub_task, metric, _label in metrics:
            s, p = per_metric.get(metric, (scale, prec))
            v0 = lookup(df0, slug, dataset_key, sub_task, metric)
            v1 = lookup(df1, slug, dataset_key, sub_task, metric)
            cells.append(fmt(v0, s, p))
            cells.append(fmt(v1, s, p))
            cells.append("")  # C2 placeholder
        rows.append((grp, name, cells))

    body = emit_group_rows(rows, n_total)
    return col_spec, top_row, sub_row, cmidrule_str, body


# ---------- table specifications ----------
def render_table(label: str, caption: str, col_spec: str, top: str, sub: str,
                 cmidrules: str, body: str, tabcolsep: str = "3pt",
                 footnote_cols: int = 0) -> str:
    return f"""\\begin{{table*}}[t]
\\centering
\\scriptsize
\\caption{{{caption}}}
\\label{{{label}}}
\\setlength{{\\tabcolsep}}{{{tabcolsep}}}
\\begin{{tabular}}{{{col_spec}}}
\\toprule
{top}
{cmidrules}
{sub}
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def main() -> None:
    df0 = load_setting(C0_DIR)
    df1 = load_setting(C1_DIR)
    out = []

    # ---- Table A: tool_detection F1 across 5 datasets ----
    datasets_A = [
        ("cholect50",  "CholecT50"),
        ("pitvis",     "PitVis"),
        ("cataracts",  "Cataracts"),
        ("autolaparo", "AutoLaparo"),
        ("grasp",      "GraSP"),
    ]
    cs, top, sub, cm, body = build_paired_columns(
        datasets_A, df0, df1, task="tool_detection", metric="f1")
    out.append(render_table(
        "tab:c0c1c2_hard_tool_detection",
        "Hard-set tool-detection performance on the selected benchmark datasets. "
        "C0 = no-tool baseline; C1 = visual-perception condition; "
        "C2 = perception + knowledge-retrieval condition. "
        "We report F1 scores (\\%); higher is better.",
        cs, top, sub, cm, body, tabcolsep="2.5pt"))

    # ---- Table B: triplet_detection on CholecT50 ----
    metrics_B = [
        ("triplet_detection", "f1",            "Triplet F1"),
        ("triplet_detection", "instrument_f1", "Instr. F1"),
        ("triplet_detection", "verb_f1",       "Verb F1"),
        ("triplet_detection", "target_f1",     "Target F1"),
    ]
    cs, top, sub, cm, body = build_metric_groups(
        metrics_B, df0, df1, dataset_key="cholect50", task="triplet_detection")
    out.append(render_table(
        "tab:c0c1c2_hard_triplet_detection",
        "Hard-set triplet-detection performance on CholecT50. "
        "C0 = no-tool baseline; C1 = visual-perception; C2 = perception + knowledge retrieval. "
        "We report triplet-, instrument-, verb-, and target-level F1 scores (\\%); higher is better.",
        cs, top, sub, cm, body, tabcolsep="2.5pt"))

    # ---- Table C: phase_recognition accuracy across 7 datasets ----
    datasets_C = [
        ("cataract-101",     "Cataract-101"),
        ("cholec80",         "Cholec80"),
        ("autolaparo",       "AutoLaparo"),
        ("grasp",            "GraSP"),
        ("heico",            "HeiCo"),
        ("pitvis",           "PitVis"),
        ("multibypass140",   "MultiBypass140"),
    ]
    cs, top, sub, cm, body = build_paired_columns(
        datasets_C, df0, df1, task="phase_recognition", metric="accuracy")
    out.append(render_table(
        "tab:c0c1c2_hard_phase_recognition",
        "Hard-set phase-recognition performance on the selected benchmark datasets. "
        "C0 = no-tool baseline; C1 = visual-perception; C2 = perception + knowledge retrieval. "
        "We report accuracy (\\%); higher is better.",
        cs, top, sub, cm, body, tabcolsep="1.6pt"))

    # ---- Table D: CVS assessment on Cholec80-CVS ----
    metrics_D = [
        ("cvs_assessment", "accuracy",             "Acc."),
        ("cvs_assessment", "mean_weighted_kappa",  r"$\kappa$"),
    ]
    cs, top, sub, cm, body = build_metric_groups(
        metrics_D, df0, df1, dataset_key="cholec80-CVS", task="cvs_assessment")
    out.append(render_table(
        "tab:c0c1c2_hard_cvs",
        "Hard-set CVS-assessment performance on Cholec80-CVS. "
        "C0 = no-tool baseline; C1 = visual-perception; C2 = perception + knowledge retrieval. "
        "We report overall accuracy and mean weighted kappa (\\%); higher is better.",
        cs, top, sub, cm, body, tabcolsep="4pt"))

    # ---- Table E: skill assessment on HeiChole ----
    metrics_E = [
        ("skill_assessment",            "mean_weighted_kappa", r"Skill $\kappa$"),
        ("calot_skill_assessment",      "mean_weighted_kappa", r"Calot $\kappa$"),
        ("dissection_skill_assessment", "mean_weighted_kappa", r"Dissection $\kappa$"),
    ]
    cs, top, sub, cm, body = build_metric_groups(
        metrics_E, df0, df1, dataset_key="heichole", task="skill_assessment")  # task ignored per metric
    out.append(render_table(
        "tab:c0c1c2_hard_skill",
        "Hard-set surgical-skill assessment on HeiChole. "
        "C0 = no-tool baseline; C1 = visual-perception; C2 = perception + knowledge retrieval. "
        "We report mean weighted kappa (\\%) for the overall, Calot-triangle, and dissection skill rubrics; higher is better.",
        cs, top, sub, cm, body, tabcolsep="2.5pt"))

    # ---- Table F: tool localization on CholecT50 ----
    metrics_F = [
        ("tool_localization", "f1@0.5",        "F1@0.5"),
        ("tool_localization", "miou",          "mIoU"),
        ("tool_localization", "precision@0.5", "Prec.@0.5"),
        ("tool_localization", "recall@0.5",    "Rec.@0.5"),
    ]
    cs, top, sub, cm, body = build_metric_groups(
        metrics_F, df0, df1, dataset_key="cholect50", task="tool_localization")
    out.append(render_table(
        "tab:c0c1c2_hard_tool_localization",
        "Hard-set tool-localization performance on CholecT50. "
        "C0 = no-tool baseline; C1 = visual-perception; C2 = perception + knowledge retrieval. "
        "We report detection F1@0.5, mIoU, precision@0.5, and recall@0.5 (\\%); higher is better.",
        cs, top, sub, cm, body, tabcolsep="2.5pt"))

    # ---- Table G: action recognition on HeiChole ----
    metrics_G = [
        ("action_recognition", "f1",         "F1"),
        ("action_recognition", "precision",  "Precision"),
        ("action_recognition", "recall",     "Recall"),
        ("action_recognition", "accuracy",   "Acc."),
    ]
    cs, top, sub, cm, body = build_metric_groups(
        metrics_G, df0, df1, dataset_key="heichole", task="action_recognition")
    out.append(render_table(
        "tab:c0c1c2_hard_action_recognition",
        "Hard-set action-recognition performance on HeiChole. "
        "C0 = no-tool baseline; C1 = visual-perception; C2 = perception + knowledge retrieval. "
        "We report F1, precision, recall, and accuracy (\\%); higher is better.",
        cs, top, sub, cm, body, tabcolsep="2.5pt"))

    # write
    out_path = ROOT / "paper" / "tables" / "c0_c1_c2_hard_tables.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
