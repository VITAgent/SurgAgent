#!/usr/bin/env python3
"""Emit paper-ready LaTeX: (1) main-table Rank column with CIs + significance
stars + caption, (2) appendix full CI table (model x axis, value [95% CI]).

Point estimates come from the eval_results snapshots (reproducing the published
Table 2 exactly, with Skill as the 3-task macro = 14.3). CIs come from the
video-clustered bootstrap (results/v0/stage1_stats/bootstrap_results.json).
"""
from __future__ import annotations
import json, sys, statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import build_c0_full_suite_summary as c0  # load_per_model, MODEL_DISPLAY

BOOT = json.load(open(REPO / "results/v0/stage1_stats/bootstrap_results.json"))
per_model = c0.load_per_model(REPO / "eval_results/v0/no_tool")  # keyed by HF name
# display name (used by bootstrap/PUB_RANK) -> HF name (used by per_model)
DISP2HF = {disp: hf for hf, (disp, _grp) in c0.MODEL_DISPLAY.items()}

TOOLD = ["autolaparo", "cataracts", "cholect50", "grasp", "pitvis"]
PHASE = ["autolaparo", "cataract-101", "cholec80", "grasp", "heico",
         "multibypass140", "pitvis"]
SKILL = ["skill_assessment", "calot_skill_assessment", "dissection_skill_assessment"]
# axis -> (label, cells[(ds,task,key)], boot_key, ci_only)
AXES = [
    ("Tool Det", [(d, "tool_detection", "macro_f1") for d in TOOLD], "tool_det_f1", False),
    ("Triplet Det", [("cholect50", "triplet_detection", "macro_f1")], "triplet_f1", True),
    ("Tool Loc", [("cholect50", "tool_localization", "f1@0.5")], "tool_loc_f1", True),
    ("Phase Rec", [(d, "phase_recognition", "accuracy") for d in PHASE], "phase_acc", False),
    ("Action Rec", [("heichole", "action_recognition", "macro_f1")], "action_f1", False),
    ("CVS Ass", [("cholec80-CVS", "cvs_assessment", "mean_weighted_kappa")], "cvs_kappa", False),
    ("Skill Ass", [("heichole", t, "mean_weighted_kappa") for t in SKILL], "skill_kappa", False),
]
# published Rank points (verbatim from the paper's Table 2)
PUB_RANK = {"Qwen3-VL-32B": 3.3, "Qwen3-VL-8B-Thinking": 5.9, "InternVL2.5-78B": 6.7,
            "HuatuoGPT-Vision-34B": 7.0, "GPT-4o-mini": 7.7, "Qwen3-VL-8B": 7.7,
            "Qwen2.5-VL-72B": 7.9, "Claude-Haiku-4.5": 8.9, "Lingshu-32B": 8.6,
            "MedGemma-27B": 8.6, "InternVL3-14B": 9.1, "Gemma3-27B": 9.6,
            "Pixtral-12B": 10.1, "Qwen2.5-VL-32B": 10.3, "Qwen2.5-VL-7B": 10.9,
            "InternVL2.5-8B": 11.1, "InternVL2.5-26B": 12.0}


def point(model, cells):
    hf = DISP2HF.get(model, model)
    vals = [per_model.get(hf, {}).get(ds, {}).get(task, {}).get(key)
            for ds, task, key in cells]
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def ci(model, boot_key):
    c = BOOT["per_axis"].get(boot_key, {}).get(model)
    return (c["ci_lo"], c["ci_hi"]) if c else None


# significant winner cells after FDR
sig = {(p["axis"], p["model_1"]) for p in BOOT["pairwise_significance"] if p.get("reject")}
models = sorted(PUB_RANK, key=lambda m: PUB_RANK[m])

# ------------------------------------------------------------------ appendix
rows = []
best = {}
for label, cells, bk, _ in AXES:
    vals = {m: point(m, cells) for m in models}
    best[bk] = max((m for m in models if vals[m] is not None),
                   key=lambda m: vals[m], default=None)
hdr = "Model & " + " & ".join(f"{lab}" + ("$^\\dagger$" if co else "")
                              for lab, _, _, co in AXES) + " \\\\"
for m in models:
    cells_out = []
    for label, cells, bk, _ in AXES:
        p = point(m, cells)
        cc = ci(m, bk)
        if p is None:
            cells_out.append("--"); continue
        s = f"{p*100:.1f}"
        if cc:
            s += f"\\,{{\\fontsize{{5}}{{5}}\\selectfont[{cc[0]*100:.1f},{cc[1]*100:.1f}]}}"
        if m == best[bk]:
            s = "\\textbf{" + f"{p*100:.1f}" + "}" + (s[len(f"{p*100:.1f}"):])
            if (bk, m) in sig:
                s = s.replace("}", "}\\textsuperscript{*}", 1)
        cells_out.append(s)
    rows.append(f"{m} & " + " & ".join(cells_out) + " \\\\")

appendix = (
    "% ===== Appendix: Stage-1 with video-clustered bootstrap 95% CIs =====\n"
    "\\begin{table}[t]\\centering\\tiny\\setlength{\\tabcolsep}{3pt}\n"
    "\\caption{Stage~I with 95\\% CIs (video-clustered bootstrap, 1000 resamples). "
    "Values $\\times100$; workflow axes use weighted $\\kappa$. \\textbf{bold}=best; "
    "\\textsuperscript{*}=significantly $>$ runner-up (paired clustered bootstrap, "
    "BH-FDR $q\\le0.05$). $^\\dagger$single-dataset ($\\le$5 videos): CI only.}\n"
    "\\label{tab:c0_ci}\n\\begin{tabular}{@{}l ccccccc@{}}\n\\toprule\n"
    + hdr + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
)
(REPO / "results/v0/stage1_stats/appendix_ci_table.tex").write_text(appendix)

# ------------------------------------------------------------------ main patch
print("=" * 70)
print("MAIN-TABLE PATCH")
print("=" * 70)
print("\n[Rank column] replace each Rank value with (point from paper + boot CI):")
for m in models:
    b = BOOT["ranking"].get(m, {})
    lo, hi = b.get("mean_rank_ci_lo"), b.get("mean_rank_ci_hi")
    p1 = b.get("p_rank1", 0)
    print(f"  {m:<24} {PUB_RANK[m]:.1f}\\,{{\\fontsize{{5}}{{5}}\\selectfont"
          f"[{lo:.1f},{hi:.1f}]}}   (P(rank1)={p1:.2f})")

print("\n[Significance stars] add \\textsuperscript{*} to these BEST cells:")
for p in BOOT["pairwise_significance"]:
    if p.get("reject"):
        print(f"  {p['axis_label']:<12} {p['model_1']}  (> {p['model_2']}, q={p['p_adj']:.3f})")

print("\n[Caption] append:")
print(r"""  Rank is shown with 95\% CIs from a video-clustered bootstrap (1000
  resamples); Qwen3-VL-32B holds rank~1 in 98\% of resamples.
  \textsuperscript{*}: metric significantly exceeds the runner-up (paired
  clustered bootstrap, BH-FDR $q\le0.05$). $^\dagger$Triplet Det.\ and Tool
  Loc.\ are single-dataset ($\le$5 videos): CI reported, no significance test.""")
print(f"\nAppendix table -> results/v0/stage1_stats/appendix_ci_table.tex")
