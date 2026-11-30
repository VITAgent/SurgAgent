"""Type-1 tool-effect significance: PAIRED video-clustered bootstrap (c2 vs no_tool).

Question (rebuttal, paper Table 3 / AC's "tool improvements and regressions"):
does the Full tool condition (c2 = perceive+retrieve+submit) change performance
relative to no_tool, per (model x task axis), on the hard set?

Method
------
Reuse ``tool_effect_per_video.jsonl`` (built + gated by
``compute_tool_effect_per_video.py``). The natural cluster is a VIDEO; the pairing
is c2 vs no_tool on the SAME video (identical inputs, hard task_ids). For B=1000
resamples with ``np.random.default_rng(20260725)``:

  * within each dataset, resample its videos WITH REPLACEMENT (one draw shared by
    c2 and no_tool -> paired; and shared by tasks with an identical video set, as
    in Stage 1);
  * for each axis recompute the c2 pooled metric and the no_tool pooled metric on
    those same resampled videos, macro-average across the axis's datasets, and
    take Delta = c2 - no_tool (all rank axes are higher-is-better).

Per (model, axis): Delta point estimate (full data, each video once), 95%
percentile CI, and a two-sided bootstrap p-value = 2*min(frac(D*>0), frac(D*<0)).
Benjamini-Hochberg FDR (by hand) across the family of all (model, non-CI-only
axis) tests. Significant cells are IMPROVEMENT (Delta>0) or REGRESSION (Delta<0).

CI-only axes (their sole dataset has < 6 videos on the hard set: Triplet Det =
cholect50 5 videos, Tool Loc = cholect50 1 video) get Delta + CI only, no p-value
and no significance claim.

Outputs
-------
* results/v0/stage1_stats/tool_effect_results.json
* results/v0/stage1_stats/tool_effect_table.tex  (Table-3-style Delta [lo,hi] x100)
* a readable console summary + one-line verdict.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _metric_bridge as mb  # noqa: E402

STATS_DIR = mb.REPO_ROOT / "results" / "v0" / "stage1_stats"
PER_VIDEO_PATH = STATS_DIR / "tool_effect_per_video.jsonl"
OUT_JSON = STATS_DIR / "tool_effect_results.json"
OUT_TEX = STATS_DIR / "tool_effect_table.tex"

N_BOOT = 1000
SEED = 20260725
MIN_VIDEOS_FOR_SIGNIFICANCE = 6
ALPHA = 0.05

# The 7 ranking axes, all higher-is-better; Triplet/Tool Loc are CI-only.
RANK_AXES = mb.RANK_AXES
CI_ONLY_AXES = mb.CI_ONLY_AXES

# Display-only tool-effect axes (not in the FDR family, not in the .tex table):
# CVS accuracy (higher better) and Skill MAE (LOWER better -> negative Delta is an
# improvement). Reported with Delta + CI only.
DISPLAY_EXTRA = mb.AXES_DISPLAY_EXTRA


# ---------------------------------------------------------------------------
# Model display names / order (mirror build_c0_full_suite_summary.py)
# ---------------------------------------------------------------------------

def _load_build_c0():
    path = mb.REPO_ROOT / "scripts" / "build_c0_full_suite_summary.py"
    spec = importlib.util.spec_from_file_location("_build_c0", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BC0 = _load_build_c0()
MODEL_DISPLAY = _BC0.MODEL_DISPLAY
MODEL_ORDER = list(MODEL_DISPLAY.keys())


def disp(model_hf: str) -> str:
    return MODEL_DISPLAY.get(model_hf, (model_hf, "?"))[0]


# ---------------------------------------------------------------------------
# Load per-video paired sufficient statistics
# ---------------------------------------------------------------------------

def load_cells():
    """cells[(model, dataset, task)] = {family, c2:{vid:stat}, notool:{vid:stat}}."""
    cells: dict = {}
    with PER_VIDEO_PATH.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["model"], r["dataset"], r["task"])
            cell = cells.setdefault(
                key, {"family": r["family"], "c2": {}, "notool": {}})
            cell["c2"][r["video_id"]] = r["stats_c2"]
            if r["stats_notool"] is not None:
                cell["notool"][r["video_id"]] = r["stats_notool"]
    return cells


# ---------------------------------------------------------------------------
# Pooled cell metric over a resampled multiset of videos (per condition)
# ---------------------------------------------------------------------------

def _pool_macro_f1(videos: dict, vid_mult: dict) -> float:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    gt_classes: set[str] = set()
    for vid, mult in vid_mult.items():
        st = videos.get(vid)
        if st is None:
            continue
        for c, (tp, fp, fn) in st["counts"].items():
            counts[c][0] += tp * mult
            counts[c][1] += fp * mult
            counts[c][2] += fn * mult
        gt_classes |= set(st["gt_classes"])
    return mb.macro_f1_from_counts({c: tuple(v) for c, v in counts.items()}, gt_classes)


def _pool_accuracy(videos: dict, vid_mult: dict) -> float:
    correct = n = 0
    for vid, mult in vid_mult.items():
        st = videos.get(vid)
        if st is None:
            continue
        correct += st["correct"] * mult
        n += st["n"] * mult
    return mb.accuracy_from_counts(correct, n)


def _pool_raw_frames(videos: dict, vid_mult: dict):
    preds, gts = [], []
    for vid, mult in vid_mult.items():
        st = videos.get(vid)
        if st is None:
            continue
        for _ in range(mult):
            for p, g in st["frames"]:
                preds.append(p)
                gts.append(g)
    return preds, gts


def cell_metric(family: str, videos: dict, key: str, vid_mult: dict):
    """Pooled value of metric ``key`` for one cell/condition over the resample."""
    if family == "macro_f1":
        return _pool_macro_f1(videos, vid_mult)
    if family == "accuracy":
        return _pool_accuracy(videos, vid_mult)
    preds, gts = _pool_raw_frames(videos, vid_mult)
    if not preds:
        return None
    if family == "localization":
        return mb.compute_localization_metrics(preds, gts).get(key)
    if family == "cvs":
        if key == "mean_weighted_kappa":
            return mb.compute_per_key_weighted_kappa(preds, gts)["mean_weighted_kappa"]
        return mb.compute_per_key_accuracy(preds, gts)["mean_per_key_accuracy"]
    if family == "skill":
        if key == "mean_weighted_kappa":
            return mb.compute_per_key_weighted_kappa(preds, gts)["mean_weighted_kappa"]
        return mb.compute_per_key_mae(preds, gts)["overall_mae"]
    return None


def axis_condition_value(cells: dict, model: str, axis_cfg: dict, cond: str,
                         resample_cell: dict):
    """Macro-average one axis for one model + condition over a video resample."""
    vals = []
    for ds, task, key in axis_cfg["cells"]:
        cell = cells.get((model, ds, task))
        if cell is None:
            continue
        v = cell_metric(cell["family"], cell[cond], key,
                        resample_cell.get((ds, task), {}))
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


def axis_delta(cells: dict, model: str, axis_cfg: dict, resample_cell: dict):
    """Delta = axis(c2) - axis(no_tool) over the SAME resample (paired)."""
    a_c2 = axis_condition_value(cells, model, axis_cfg, "c2", resample_cell)
    a_nt = axis_condition_value(cells, model, axis_cfg, "notool", resample_cell)
    if a_c2 is None or a_nt is None:
        return None, a_c2, a_nt
    return a_c2 - a_nt, a_c2, a_nt


# ---------------------------------------------------------------------------
# Resampling groups (mirror Stage-1: dataset + identical video set share a draw)
# ---------------------------------------------------------------------------

def build_resample_groups(cells: dict):
    all_axes = {**mb.AXES, **DISPLAY_EXTRA}
    axis_cells = {(ds, task) for cfg in all_axes.values()
                  for ds, task, _k in cfg["cells"]}
    # (ds, task) -> set of video ids (union of c2/notool; they are identical)
    sig: dict[tuple, set] = defaultdict(set)
    mismatch = []
    for (m, ds, task), cell in cells.items():
        if (ds, task) not in axis_cells:
            continue
        vc2 = set(cell["c2"].keys())
        vnt = set(cell["notool"].keys())
        if vc2 != vnt:
            mismatch.append((m, ds, task, len(vc2 - vnt), len(vnt - vc2)))
        sig[(ds, task)].update(vc2 | vnt)

    cell_group: dict[tuple, tuple] = {}
    group_videos: dict[tuple, np.ndarray] = {}
    cell_nvid: dict[tuple, int] = {}
    for (ds, task), vids in sig.items():
        gid = (ds, frozenset(vids))
        cell_group[(ds, task)] = gid
        if gid not in group_videos:
            group_videos[gid] = np.array(sorted(vids), dtype=object)
        cell_nvid[(ds, task)] = len(vids)
    return cell_group, group_videos, cell_nvid, mismatch


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR (by hand)
# ---------------------------------------------------------------------------

def benjamini_hochberg(pvals: list[float], alpha: float = ALPHA) -> list[dict]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    p_adj = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = pvals[idx] * m / rank
        prev = min(prev, val)
        p_adj[idx] = min(1.0, prev)
    return [{"p": pvals[i], "p_adj": p_adj[i], "reject": p_adj[i] <= alpha}
            for i in range(m)]


def ci95(arr: np.ndarray):
    a = arr[np.isfinite(arr)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def boot_pvalue(delta_star: np.ndarray) -> float:
    a = delta_star[np.isfinite(delta_star)]
    if a.size == 0:
        return float("nan")
    frac_gt = float(np.mean(a > 0))
    frac_lt = float(np.mean(a < 0))
    return min(1.0, 2.0 * min(frac_gt, frac_lt))


# ---------------------------------------------------------------------------
# Bootstrap driver
# ---------------------------------------------------------------------------

def run_bootstrap(cells: dict):
    cell_group, group_videos, cell_nvid, mismatch = build_resample_groups(cells)
    all_axes = {**mb.AXES, **DISPLAY_EXTRA}
    axis_names = RANK_AXES + list(DISPLAY_EXTRA.keys())

    models_with_data = {k[0] for k in cells}
    models = [m for m in MODEL_ORDER if m in models_with_data]

    # deterministic group order
    group_ids = sorted(group_videos.keys(), key=lambda g: (g[0], tuple(sorted(g[1]))))

    def resample_cell_from_groups(group_draw: dict) -> dict:
        return {ct: group_draw[gid] for ct, gid in cell_group.items()}

    # observed (point estimate): each video once
    observed_cell = {ct: {v: 1 for v in group_videos[gid]}
                     for ct, gid in cell_group.items()}
    obs = {}  # (model, axis) -> {delta, c2, notool}
    for m in models:
        for a in axis_names:
            d, c2, nt = axis_delta(cells, m, all_axes[a], observed_cell)
            obs[(m, a)] = {"delta": d, "c2": c2, "notool": nt}

    # B resamples
    rng = np.random.default_rng(SEED)
    boot_delta = {a: {m: np.full(N_BOOT, np.nan) for m in models} for a in axis_names}
    boot_c2 = {a: {m: np.full(N_BOOT, np.nan) for m in models} for a in axis_names}
    boot_nt = {a: {m: np.full(N_BOOT, np.nan) for m in models} for a in axis_names}

    for b in range(N_BOOT):
        group_draw = {}
        for gid in group_ids:
            arr = group_videos[gid]
            if len(arr) == 0:
                group_draw[gid] = {}
                continue
            idx = rng.integers(0, len(arr), len(arr))
            group_draw[gid] = dict(Counter(arr[idx].tolist()))
        resample_cell = resample_cell_from_groups(group_draw)

        for m in models:
            for a in axis_names:
                d, c2, nt = axis_delta(cells, m, all_axes[a], resample_cell)
                if d is not None:
                    boot_delta[a][m][b] = d
                    boot_c2[a][m][b] = c2
                    boot_nt[a][m][b] = nt

    return {
        "models": models,
        "axis_names": axis_names,
        "cell_nvid": cell_nvid,
        "mismatch": mismatch,
        "obs": obs,
        "boot_delta": boot_delta,
        "boot_c2": boot_c2,
        "boot_nt": boot_nt,
    }


# ---------------------------------------------------------------------------
# Significance (BH-FDR over non-CI-only (model, axis) tests)
# ---------------------------------------------------------------------------

def compute_significance(res: dict) -> dict:
    models = res["models"]
    tests = []  # keep order for BH mapping back
    for m in models:
        for a in RANK_AXES:
            if a in CI_ONLY_AXES:
                continue
            d_obs = res["obs"][(m, a)]["delta"]
            if d_obs is None:
                continue
            dstar = res["boot_delta"][a][m]
            if not np.any(np.isfinite(dstar)):
                continue
            p = boot_pvalue(dstar)
            tests.append({"model": m, "axis": a, "delta": d_obs, "p": p})
    bh = benjamini_hochberg([t["p"] for t in tests])
    for t, adj in zip(tests, bh):
        t["p_adj"] = adj["p_adj"]
        t["reject"] = adj["reject"]
        if adj["reject"]:
            t["verdict"] = "improvement" if t["delta"] > 0 else "regression"
        else:
            t["verdict"] = "n.s."
    # index by (model, axis)
    return {(t["model"], t["axis"]): t for t in tests}


# ---------------------------------------------------------------------------
# LaTeX table
# ---------------------------------------------------------------------------

def _esc(s: str) -> str:
    return s.replace("&", r"\&")


def write_tex(res: dict, sig: dict):
    models = res["models"]
    order = [m for m in MODEL_ORDER if m in models]
    labels = {a: mb.AXES[a]["label"] for a in RANK_AXES}

    lines = []
    lines.append("% Type-1 tool-effect: Delta = c2 (Full tools) - no_tool, hard set, x100.")
    lines.append("%% Paired video-clustered bootstrap (B=%d, seed=%d); 95%% CI in brackets."
                 % (N_BOOT, SEED))
    lines.append(r"%% \textsuperscript{+}=significant improvement, \textsuperscript{-}=significant regression (BH-FDR, alpha=%.2f)." % ALPHA)
    lines.append(r"% $^\dagger$ Triplet Det / Tool Loc: CI-only (<6 videos), no significance test.")
    lines.append(r"\begin{tabular}{l" + "r" * len(RANK_AXES) + "}")
    lines.append(r"\toprule")
    header = ["Model"]
    for a in RANK_AXES:
        h = _esc(labels[a])
        if a in CI_ONLY_AXES:
            h = h + r"$^\dagger$"
        header.append(h)
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")

    for m in order:
        row = [_esc(disp(m))]
        for a in RANK_AXES:
            o = res["obs"][(m, a)]
            d = o["delta"]
            if d is None:
                row.append("--")
                continue
            lo, hi = ci95(res["boot_delta"][a][m])
            cell = f"${d*100:+.1f}\\,[{lo*100:.1f}, {hi*100:.1f}]$"
            if a not in CI_ONLY_AXES:
                t = sig.get((m, a))
                if t and t["reject"]:
                    cell += r"\textsuperscript{+}" if t["delta"] > 0 else r"\textsuperscript{-}"
            row.append(cell)
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    OUT_TEX.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Reporting + serialization
# ---------------------------------------------------------------------------

def summarize_and_save(res: dict, sig: dict):
    models = res["models"]
    order = [m for m in MODEL_ORDER if m in models]
    cell_nvid = res["cell_nvid"]

    print("\n" + "=" * 96)
    print("TYPE-1 TOOL-EFFECT PAIRED BOOTSTRAP  (B=%d, seed=%d)  —  c2 (Full tools) vs no_tool, hard set"
          % (N_BOOT, SEED))
    print("=" * 96)

    if res["mismatch"]:
        print("\n[WARN] c2/no_tool video-set mismatches (should be none):")
        for m, ds, t, a, b in res["mismatch"][:20]:
            print(f"    {m} {ds}/{t}: c2-only={a} notool-only={b}")

    print("\nVideos per axis cell (cluster counts):")
    seen = set()
    for a in RANK_AXES:
        for ds, task, _k in mb.AXES[a]["cells"]:
            if (ds, task) in seen:
                continue
            seen.add((ds, task))
            n = cell_nvid.get((ds, task), 0)
            flag = "   <-- < %d videos (CI-only)" % MIN_VIDEOS_FOR_SIGNIFICANCE \
                if n < MIN_VIDEOS_FOR_SIGNIFICANCE else ""
            print(f"    {a:14s} {ds+'/'+task:34s} {n:3d}{flag}")

    # ---- per (model, axis) table ----
    print("\nDelta = c2 - no_tool (x100) with 95%% CI  [+ improvement / - regression after BH-FDR]:")
    header = f"    {'model':<22}"
    for a in RANK_AXES:
        header += f"{mb.AXES[a]['label'][:11]:>19}"
    print(header)
    for m in order:
        row = f"    {disp(m):<22}"
        for a in RANK_AXES:
            o = res["obs"][(m, a)]
            d = o["delta"]
            if d is None:
                row += f"{'--':>19}"
                continue
            lo, hi = ci95(res["boot_delta"][a][m])
            mark = " "
            if a not in CI_ONLY_AXES:
                t = sig.get((m, a))
                if t and t["reject"]:
                    mark = "+" if t["delta"] > 0 else "-"
            cellstr = f"{d*100:+.1f}[{lo*100:.0f},{hi*100:.0f}]{mark}"
            row += cellstr.rjust(19)
        print(row)
    print(f"    (Triplet Det / Tool Loc are CI-only: {', '.join(mb.AXES[a]['label'] for a in CI_ONLY_AXES)} "
          f"-> Delta+CI only, no significance)")

    # ---- significance rollup ----
    improvements = [t for t in sig.values() if t["verdict"] == "improvement"]
    regressions = [t for t in sig.values() if t["verdict"] == "regression"]
    n_tests = len(sig)
    print("\n" + "-" * 96)
    print("SIGNIFICANCE ROLLUP (BH-FDR, alpha=%.2f, over %d non-CI-only (model,axis) tests):" % (ALPHA, n_tests))
    print(f"    Significant IMPROVEMENTS (c2 > no_tool): {len(improvements)}")
    print(f"    Significant REGRESSIONS  (c2 < no_tool): {len(regressions)}")

    if improvements:
        print("\n    Improvements (model / axis / Delta x100 / p_adj):")
        for t in sorted(improvements, key=lambda x: x["p_adj"]):
            print(f"      {disp(t['model']):<22} {mb.AXES[t['axis']]['label']:<11} "
                  f"d={t['delta']*100:+6.2f}  p={t['p']:.3f}  p_adj={t['p_adj']:.3f}")
    if regressions:
        print("\n    Regressions (model / axis / Delta x100 / p_adj):")
        for t in sorted(regressions, key=lambda x: x["p_adj"]):
            print(f"      {disp(t['model']):<22} {mb.AXES[t['axis']]['label']:<11} "
                  f"d={t['delta']*100:+6.2f}  p={t['p']:.3f}  p_adj={t['p_adj']:.3f}")

    # ---- per-model headline ----
    print("\n" + "-" * 96)
    print("PER-MODEL HEADLINE (which axes significantly improved / regressed):")
    for m in order:
        imp = [mb.AXES[t["axis"]]["label"] for t in improvements if t["model"] == m]
        reg = [mb.AXES[t["axis"]]["label"] for t in regressions if t["model"] == m]
        if imp or reg:
            verdict = ("HELPS" if imp and not reg else
                       "HURTS" if reg and not imp else "MIXED")
        else:
            verdict = "no sig. effect"
        parts = []
        if imp:
            parts.append("improves: " + ", ".join(imp))
        if reg:
            parts.append("regresses: " + ", ".join(reg))
        print(f"    {disp(m):<22} {verdict:<15} {'; '.join(parts)}")

    # ---- overall verdict ----
    print("\n" + "-" * 96)
    if len(improvements) > len(regressions):
        overall = (f"NET POSITIVE — Full tools produce more significant improvements "
                   f"({len(improvements)}) than regressions ({len(regressions)}).")
    elif len(regressions) > len(improvements):
        overall = (f"NET NEGATIVE — Full tools produce more significant regressions "
                   f"({len(regressions)}) than improvements ({len(improvements)}).")
    elif improvements or regressions:
        overall = (f"MIXED — equal significant improvements and regressions "
                   f"({len(improvements)} vs {len(regressions)}).")
    else:
        overall = "NO SIGNIFICANT EFFECT — no (model, axis) cell shows a significant tool effect."
    print("VERDICT:", overall)
    print("-" * 96)

    # ---- serialize ----
    def pack(res_axis, m, a):
        o = res["obs"][(m, a)]
        lo, hi = ci95(res["boot_delta"][a][m])
        c2_lo, c2_hi = ci95(res["boot_c2"][a][m])
        nt_lo, nt_hi = ci95(res["boot_nt"][a][m])
        rec = {
            "delta": o["delta"], "delta_ci_lo": lo, "delta_ci_hi": hi,
            "c2": o["c2"], "c2_ci_lo": c2_lo, "c2_ci_hi": c2_hi,
            "no_tool": o["notool"], "no_tool_ci_lo": nt_lo, "no_tool_ci_hi": nt_hi,
        }
        t = sig.get((m, a))
        if a in CI_ONLY_AXES:
            rec["ci_only"] = True
        elif t is not None:
            rec.update({"p": t["p"], "p_adj": t["p_adj"],
                        "reject": t["reject"], "verdict": t["verdict"]})
        return rec

    out = {
        "config": {
            "comparison": "c2 (perceive+retrieve+submit) minus no_tool",
            "set": "hard (c2 task_ids)",
            "n_boot": N_BOOT, "seed": SEED, "alpha": ALPHA,
            "min_videos_for_significance": MIN_VIDEOS_FOR_SIGNIFICANCE,
            "ci_only_axes": sorted(CI_ONLY_AXES),
            "rank_axes": RANK_AXES,
            "pvalue": "two-sided bootstrap = 2*min(frac(D*>0), frac(D*<0))",
            "fdr": "Benjamini-Hochberg over all non-CI-only (model, axis) tests",
        },
        "axis_labels": {a: mb.AXES[a]["label"] for a in RANK_AXES},
        "video_counts_per_axis_cell": {
            f"{ds}/{task}": n for (ds, task), n in sorted(cell_nvid.items())},
        "per_model_axis": {
            disp(m): {a: pack(res, m, a) for a in RANK_AXES
                      if res["obs"][(m, a)]["delta"] is not None}
            for m in order
        },
        "display_extra": {
            "note": "cvs_acc higher-is-better; skill_mae LOWER-is-better "
                    "(negative Delta = improvement). Delta+CI only, no significance.",
            "axes": {a: DISPLAY_EXTRA[a]["label"] for a in DISPLAY_EXTRA},
            "per_model_axis": {
                disp(m): {a: {
                    "delta": res["obs"][(m, a)]["delta"],
                    "delta_ci_lo": ci95(res["boot_delta"][a][m])[0],
                    "delta_ci_hi": ci95(res["boot_delta"][a][m])[1],
                    "higher_better": DISPLAY_EXTRA[a]["higher_better"],
                } for a in DISPLAY_EXTRA if res["obs"][(m, a)]["delta"] is not None}
                for m in order
            },
        },
        "significance": {
            "n_tests": n_tests,
            "n_improvements": len(improvements),
            "n_regressions": len(regressions),
            "improvements": [
                {"model": disp(t["model"]), "axis": mb.AXES[t["axis"]]["label"],
                 "delta": t["delta"], "p": t["p"], "p_adj": t["p_adj"]}
                for t in sorted(improvements, key=lambda x: x["p_adj"])],
            "regressions": [
                {"model": disp(t["model"]), "axis": mb.AXES[t["axis"]]["label"],
                 "delta": t["delta"], "p": t["p"], "p_adj": t["p_adj"]}
                for t in sorted(regressions, key=lambda x: x["p_adj"])],
        },
        "verdict": overall,
    }
    with OUT_JSON.open("w") as f:
        json.dump(out, f, indent=2)
    write_tex(res, sig)
    print(f"\nSaved: {OUT_JSON}")
    print(f"Saved: {OUT_TEX}")


def main():
    if not PER_VIDEO_PATH.is_file():
        print(f"Missing {PER_VIDEO_PATH}; run compute_tool_effect_per_video.py first.")
        sys.exit(1)
    cells = load_cells()
    res = run_bootstrap(cells)
    sig = compute_significance(res)
    summarize_and_save(res, sig)


if __name__ == "__main__":
    main()
