#!/usr/bin/env python3
"""Format the Stage-1 clustered-bootstrap results into readable tables.

Reads results/v0/stage1_stats/bootstrap_results.json and emits:
  - results/v0/stage1_stats/stage1_table.md   (full model x axis matrix, value [95% CI])
  - stdout: ranking table + FDR-significant pairwise + verdict + caveats
Values shown x100 (percent scale, matching Table 2); kappa also x100.
"""
from __future__ import annotations
import json, os

RES = "results/v0/stage1_stats/bootstrap_results.json"
OUT = "results/v0/stage1_stats/stage1_table.md"
# 7 task axes in Table-2 order; workflow axes use the agreement-corrected kappa.
AXES = ["tool_det_f1", "triplet_f1", "tool_loc_f1", "phase_acc",
        "action_f1", "cvs_kappa", "skill_kappa"]


def main():
    d = json.load(open(RES))
    lab = d["axis_labels"]
    per = d["per_axis"]
    rank = d["ranking"]
    ci_only = set(d["config"]["ci_only_axes"])
    models = sorted(rank, key=lambda m: rank[m]["observed_mean_rank"])

    # significant (axis, winner>runner-up) after FDR
    sig_winner = set()
    for pw in d["pairwise_significance"]:
        if pw.get("reject"):
            sig_winner.add((pw["axis"], pw["model_1"]))

    # per-axis numeric best (higher is better for all these metrics)
    best = {}
    for ax in AXES:
        cells = per.get(ax, {})
        if cells:
            best[ax] = max(cells, key=lambda m: cells[m]["point"])

    def cell(ax, m):
        c = per.get(ax, {}).get(m)
        if not c:
            return "--"
        s = f"{c['point']*100:.1f} [{c['ci_lo']*100:.1f},{c['ci_hi']*100:.1f}]"
        if m == best.get(ax):
            s = f"**{s}**"
            if (ax, m) in sig_winner:
                s += "\\*"
        return s

    # ---- full matrix -> markdown file ----
    hdr = ["Model"] + [lab[a] + (" †" if a in ci_only else "") for a in AXES] \
          + ["Mean rank [95% CI]", "P(rank1)"]
    lines = ["| " + " | ".join(hdr) + " |",
             "|" + "|".join(["---"] * len(hdr)) + "|"]
    for m in models:
        r = rank[m]
        row = [m] + [cell(a, m) for a in AXES] + [
            f"{r['observed_mean_rank']:.2f} [{r['mean_rank_ci_lo']:.2f},{r['mean_rank_ci_hi']:.2f}]",
            f"{r['p_rank1']:.2f}"]
        lines.append("| " + " | ".join(row) + " |")
    note = ("\n† CI-only (single dataset, <6 videos): no significance test — "
            "Triplet Det (cholect50, 5 videos), Tool Loc (cholect50, 1 video).\n"
            "**bold** = best per axis; \\* = significantly > runner-up "
            "(paired clustered bootstrap, BH-FDR q≤0.05). Values ×100; "
            "workflow axes use weighted κ.\n")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("# Stage-1 leaderboard with clustered-bootstrap CIs\n\n"
                         + "\n".join(lines) + "\n" + note)

    # ---- stdout: headline ranking ----
    print("=" * 72)
    print("RANKING (mean rank across 7 axes, clustered bootstrap by video)")
    print("=" * 72)
    print(f"{'Model':<24}{'mean rank [95% CI]':>24}{'P(rank1)':>10}")
    for m in models:
        r = rank[m]
        print(f"{m:<24}{r['observed_mean_rank']:>6.2f} "
              f"[{r['mean_rank_ci_lo']:.2f},{r['mean_rank_ci_hi']:.2f}]{'':>4}"
              f"{r['p_rank1']:>10.2f}")

    print("\n" + "=" * 72)
    print("FDR-significant pairwise differences (q<=0.05)")
    print("=" * 72)
    sig = [p for p in d["pairwise_significance"] if p.get("reject")]
    if not sig:
        print("  (none)")
    for p in sorted(sig, key=lambda x: x["axis_label"]):
        print(f"  [{p['axis_label']:<11}] {p['model_1']} > {p['model_2']}  "
              f"(Δ={p['obs_diff']*100:+.1f}, q={p['p_adj']:.3f})")

    print("\nQwen3-VL-32B is the single best model on axes:",
          ", ".join(d.get("qwen_axis_wins", [])))
    print("\nVERDICT:", d["verdict"])
    print(f"\nFull matrix -> {OUT}")


if __name__ == "__main__":
    main()
