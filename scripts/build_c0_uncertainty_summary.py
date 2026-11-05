"""Build a UQ/consistency summary table, structurally identical to the C0 main
table (``build_c0_full_suite_summary.py``).

Reads ``eval_results*/v1/no_tool/*_eval.json`` and, for each model, reports per
task-axis the answer-token uncertainty and the cross-seed consistency, macro-
averaged over the SAME datasets/tasks as the accuracy main table. Emits a LaTeX
table: models (grouped) x 7 task axes, each cell = ``<uncertainty> / <consistency>``.

The two per-cell numbers come from the metrics our no-tool UQ pipeline writes
into each task's ``metrics`` dict (``compute_uncertainty_metrics`` /
``compute_consistency_metrics``):
  - uncertainty: ``answer_entropy`` (default) | ``answer_nll`` | ``answer_perplexity``
  - consistency: ``consistency`` (mean agreement over the ``C(N,2)`` seed pairs —
    the probability that two independent samples give the same answer)

Model groups, dataset lists, and the JSON loader are reused verbatim from the
accuracy builder so the two tables stay row/column-aligned.

Usage::

    python scripts/build_c0_uncertainty_summary.py \
        --eval-root eval_results/v1/no_tool \
        --uncertainty answer_entropy
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any, Callable

# Reuse the accuracy table's structure so the UQ table is row/column aligned.
from build_c0_full_suite_summary import (  # noqa: E402
    GROUP_LABEL,
    GROUP_ORDER,
    MODEL_DISPLAY,
    PHASE_DATASETS,
    SKILL_TASKS,
    TOOL_DET_DATASETS,
    load_per_model,
)


def _macro(data: dict, datasets: list[str], task: str, key: str) -> float | None:
    vals = [data.get(ds, {}).get(task, {}).get(key) for ds in datasets]
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def _macro_tasks(data: dict, dataset: str, tasks: list[str], key: str) -> float | None:
    vals = [data.get(dataset, {}).get(t, {}).get(key) for t in tasks]
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


# One extractor per task axis. Each takes (model_data, metric_key) and returns
# that metric macro-averaged over the axis' datasets/tasks — identical coverage
# to the accuracy table's ``axis_values``.
AXES: list[tuple[str, Callable[[dict, str], float | None]]] = [
    ("Tool Det.",    lambda d, k: _macro(d, TOOL_DET_DATASETS, "tool_detection", k)),
    ("Triplet Det.", lambda d, k: d.get("cholect50", {}).get("triplet_detection", {}).get(k)),
    ("Tool Loc.",    lambda d, k: d.get("cholect50", {}).get("tool_localization", {}).get(k)),
    ("Phase Rec.",   lambda d, k: _macro(d, PHASE_DATASETS, "phase_recognition", k)),
    ("Action Rec.",  lambda d, k: d.get("heichole", {}).get("action_recognition", {}).get(k)),
    ("CVS Ass.",     lambda d, k: d.get("cholec80-CVS", {}).get("cvs_assessment", {}).get(k)),
    ("Skill Ass.",   lambda d, k: _macro_tasks(d, "heichole", SKILL_TASKS, k)),
]

# uncertainty label shown in the sub-header, per metric key.
_UNC_LABEL = {
    "answer_entropy": r"$H\!\downarrow$",
    "answer_nll": r"NLL$\downarrow$",
    "answer_perplexity": r"PPL$\downarrow$",
}


# Answer-token entropy under guided decoding runs to ~1e-4, so 3 decimals would
# print the whole column as "0.000". Perplexity sits near 1.0 and needs fewer.
_UNC_DECIMALS = {
    "answer_entropy": 4,
    "answer_nll": 4,
    "answer_perplexity": 3,
}
_CONSISTENCY_DECIMALS = 3


def _fmt(v: float | None, decimals: int = 3) -> str:
    return f"{v:.{decimals}f}" if v is not None else "--"


def _caption(uncertainty_key: str, unc_lbl: str, n_seeds: int) -> str:
    """Caption spelling out both metrics, including the per-task agreement predicate.

    The Tool Loc. column agrees under IoU rather than equality, so the caption has
    to say so — a reader would otherwise assume exact matching in every column.
    """
    return (
        r"\caption{No-tool answer uncertainty and cross-seed consistency on the "
        r"SurgKnowBench test set. Each cell is "
        rf"\emph{{uncertainty}} / \emph{{consistency}} ({unc_lbl} / agreement$\uparrow$), "
        r"macro-averaged over the same datasets as the accuracy main table. "
        rf"Uncertainty ({unc_lbl}) is measured on answer-value tokens only, from a "
        r"greedy pass ($T{=}0$); reasoning prose and JSON-skeleton tokens are excluded. "
        rf"Consistency is the mean agreement over the $\binom{{{n_seeds}}}{{2}}$ pairs of "
        rf"{n_seeds} sampled seeds ($T{{>}}0$) --- the probability that two independent "
        r"samples give the same answer, equivalently the observed agreement $P_i$ of "
        r"Fleiss' $\kappa$. Two samples agree iff their canonicalized answers are "
        r"identical; for Tool Loc.\ iff their detections match at $\mathrm{IoU}\geq0.5$ "
        r"with the same label, under the Hungarian matching behind $F_1@0.5$.}"
    )


def build_table(
    eval_root: Path,
    uncertainty_key: str = "answer_entropy",
    n_seeds: int = 5,
) -> str:
    per_model = load_per_model(eval_root)
    unc_lbl = _UNC_LABEL.get(uncertainty_key, uncertainty_key)
    unc_dec = _UNC_DECIMALS.get(uncertainty_key, 3)

    lines: list[str] = [
        r"\begin{table}[t]",
        r"\centering",
        r"\tiny",
        r"\setlength{\tabcolsep}{5pt}",
        _caption(uncertainty_key, unc_lbl, n_seeds),
        r"\label{tab:c0_uncertainty_summary}",
        r"\begin{tabular}{@{}l ccc cc cc@{}}",
        r"\toprule",
        r"\multirow{3}{*}{Model}",
        r"  & \multicolumn{3}{c}{Spatial Recognition}",
        r"  & \multicolumn{2}{c}{Temporal Reasoning}",
        r"  & \multicolumn{2}{c}{Workflow Assessment} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}",
        r" & Tool Det. & Triplet Det. & Tool Loc. & Phase Rec. & Action Rec. "
        r"& CVS Ass. & Skill Ass. \\",
        r" & \multicolumn{7}{c}{\scriptsize " + unc_lbl
        + r" / agreement$\uparrow$} \\",
        r"\midrule",
    ]

    for grp in GROUP_ORDER:
        members = [(m, disp) for m, (disp, g) in MODEL_DISPLAY.items() if g == grp]
        if not members:
            continue
        lines.append(r"\multicolumn{8}{@{}l}{\textit{" + GROUP_LABEL[grp] + r"}}\\")
        lines.append(r"\cmidrule{1-8}")
        for model, disp in members:
            data = per_model.get(model, {})
            cells = []
            for _label, extract in AXES:
                u = extract(data, uncertainty_key)
                c = extract(data, "consistency")
                cells.append(f"{_fmt(u, unc_dec)} / {_fmt(c, _CONSISTENCY_DECIMALS)}")
            lines.append(f"{disp} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    else:
        lines.append(r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the C0 UQ/consistency summary table")
    ap.add_argument(
        "--eval-root",
        default="eval_results/v1/no_tool",
        help="Directory of *_eval.json files (default: eval_results/v1/no_tool)",
    )
    ap.add_argument(
        "--uncertainty",
        default="answer_entropy",
        choices=["answer_entropy", "answer_nll", "answer_perplexity"],
        help="Which answer-token uncertainty metric to show (default: answer_entropy)",
    )
    ap.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Seed rollouts behind the consistency column; only names N in the caption",
    )
    args = ap.parse_args()
    print(build_table(Path(args.eval_root), args.uncertainty, args.n_seeds))


if __name__ == "__main__":
    main()
