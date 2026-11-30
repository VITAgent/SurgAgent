"""Video-clustered bootstrap for the Stage-1 (no_tool) Table-2 leaderboard.

Adds statistical backing (95% CIs + significance) to the ranking claims by
resampling VIDEOS with replacement (the natural cluster: frames within a video
are highly correlated) and recomputing every axis metric from the resampled
videos' pooled frames, reusing the paper's exact scorers via
``per_video_scores.jsonl`` sufficient statistics.

Outputs
-------
* Per (model, axis): point estimate + 95% percentile CI.
* Ranking: each resample -> each model's mean column-rank across the 7 axes
  (mirrors ``build_c0_full_suite_summary.rank_models``); we report P(rank==1),
  the 95% CI of mean rank, and the ordinal-rank distribution for the top models.
* Pairwise significance: for each axis, the #1 model vs the #2 (and any model
  whose CI overlaps #1), via the PAIRED clustered bootstrap on the score
  difference (same resampled videos for both models); two-sided p from sign
  flips, then Benjamini-Hochberg FDR (implemented by hand).
* Honesty flags: axes whose only dataset has < 6 videos (Triplet Det, Tool Loc)
  are reported CI-only and excluded from significance claims.

Determinism: ``np.random.default_rng(20260725)``.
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
PER_VIDEO_PATH = STATS_DIR / "per_video_scores.jsonl"
OUT_PATH = STATS_DIR / "bootstrap_results.json"

N_BOOT = 1000
SEED = 20260725
MIN_VIDEOS_FOR_SIGNIFICANCE = 6


# ---------------------------------------------------------------------------
# Model universe / display names (mirror build_c0_full_suite_summary.py)
# ---------------------------------------------------------------------------

def _load_build_c0():
    path = mb.REPO_ROOT / "scripts" / "build_c0_full_suite_summary.py"
    spec = importlib.util.spec_from_file_location("_build_c0", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BC0 = _load_build_c0()
MODEL_DISPLAY = _BC0.MODEL_DISPLAY          # HF name -> (display, group)
MODEL_ORDER = list(MODEL_DISPLAY.keys())    # canonical order, matches the paper


def disp(model_hf: str) -> str:
    return MODEL_DISPLAY.get(model_hf, (model_hf, "?"))[0]


# ---------------------------------------------------------------------------
# Load per-video sufficient statistics
# ---------------------------------------------------------------------------

def load_cells() -> tuple[dict, dict]:
    """Return (cells, videos_by_dataset).

    cells[(model, dataset, task)] = {
        "family": str,
        "videos": {video_id: suffstat},   # suffstat shape depends on family
    }
    videos_by_dataset[dataset] = sorted list of all video ids seen for it.
    """
    cells: dict = {}
    vids_by_ds: dict[str, set] = defaultdict(set)
    with PER_VIDEO_PATH.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            model, ds, task = r["model"], r["dataset"], r["task"]
            family = mb.TASK_FAMILY.get(task)
            if family is None:
                continue
            key = (model, ds, task)
            cell = cells.setdefault(key, {"family": family, "videos": {}})
            cell["videos"][r["video_id"]] = r["stats"]
            vids_by_ds[ds].add(r["video_id"])
    return cells, {ds: sorted(v) for ds, v in vids_by_ds.items()}


# ---------------------------------------------------------------------------
# Pooled cell metric over a resampled multiset of videos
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


def _pool_raw_frames(videos: dict, vid_mult: dict) -> tuple[list, list]:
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


def cell_metric(cell: dict, key: str, vid_mult: dict) -> float | None:
    """Pooled value of metric ``key`` for one cell over the resampled videos."""
    fam = cell["family"]
    videos = cell["videos"]
    if fam == "macro_f1":
        return _pool_macro_f1(videos, vid_mult)
    if fam == "accuracy":
        return _pool_accuracy(videos, vid_mult)
    preds, gts = _pool_raw_frames(videos, vid_mult)
    if not preds:
        return None
    if fam == "localization":
        return mb.compute_localization_metrics(preds, gts).get(key)
    if fam == "cvs":
        if key == "mean_weighted_kappa":
            return mb.compute_per_key_weighted_kappa(preds, gts)["mean_weighted_kappa"]
        return mb.compute_per_key_accuracy(preds, gts)["mean_per_key_accuracy"]
    if fam == "skill":
        if key == "mean_weighted_kappa":
            return mb.compute_per_key_weighted_kappa(preds, gts)["mean_weighted_kappa"]
        return mb.compute_per_key_mae(preds, gts)["overall_mae"]
    return None


def axis_value(cells: dict, model: str, axis: str, resample_cell: dict) -> float | None:
    """Macro-average an axis for one model over a given video resample.

    ``resample_cell[(ds, task)]`` is a ``{video_id: multiplicity}`` map shared by
    all models (paired bootstrap) and keyed per (dataset, task) — tasks that share
    a dataset but have DIFFERENT video sets (e.g. autolaparo phase vs tool_det,
    or cholect50 tool_loc vs tool_det) get independent resamples, while tasks that
    share the same video set (cholect50 tool_det+triplet; heichole action+skill)
    share one. Missing cells are dropped from the average, as in ``build_c0``.
    """
    cfg = {**mb.AXES, **mb.AXES_DISPLAY_EXTRA}[axis]
    vals = []
    for ds, task, key in cfg["cells"]:
        cell = cells.get((model, ds, task))
        if cell is None:
            continue
        v = cell_metric(cell, key, resample_cell.get((ds, task), {}))
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------------------
# Ranking (faithful to build_c0.rank_models, but unrounded)
# ---------------------------------------------------------------------------

def mean_ranks(values: dict, rank_axes: list[str]) -> dict:
    """Average column-rank across ``rank_axes`` (lower = better). Mirrors
    ``build_c0.rank_models``: eligible = models with any non-None ranked axis;
    per axis, higher-is-better sort with average-rank ties; eligible models
    missing a column get the worst rank (n+1)."""
    eligible = [m for m in values if any(values[m].get(k) is not None for k in rank_axes)]
    n = len(eligible)
    ranks: dict[str, list[float]] = {m: [] for m in eligible}
    for key in rank_axes:
        col = [(m, values[m][key]) for m in eligible if values[m].get(key) is not None]
        if not col:
            continue
        col.sort(key=lambda x: x[1], reverse=True)  # all rank axes higher-better
        i = 0
        while i < len(col):
            j = i
            while j + 1 < len(col) and col[j + 1][1] == col[i][1]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[col[k][0]].append(avg)
            i = j + 1
        present = {m for m, _ in col}
        for m in eligible:
            if m not in present:
                ranks[m].append(n + 1)
    return {m: (float(np.mean(rs)) if rs else None) for m, rs in ranks.items()}


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR (by hand, no scipy)
# ---------------------------------------------------------------------------

def benjamini_hochberg(pvals: list[float], alpha: float = 0.05) -> list[dict]:
    """Return per-test {p, p_adj, reject} in the input order (BH step-up)."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    p_adj = [0.0] * m
    prev = 1.0
    # step-up from largest p to smallest, enforcing monotonicity
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = pvals[idx] * m / rank
        prev = min(prev, val)
        p_adj[idx] = min(1.0, prev)
    return [{"p": pvals[i], "p_adj": p_adj[i], "reject": p_adj[i] <= alpha} for i in range(m)]


# ---------------------------------------------------------------------------
# Bootstrap driver
# ---------------------------------------------------------------------------

def build_resample_groups(cells: dict) -> tuple[dict, dict, dict]:
    """Group axis cells into independent bootstrap-resampling units.

    The cluster is a video, but a video only exists within a (dataset, task)'s
    own frame population. Tasks that share a dataset AND the same video set are
    resampled together (one video draw covers all its annotations, e.g. cholect50
    tool_det+triplet, heichole action+skill); tasks with different video sets on
    the same dataset (autolaparo phase vs tool_det; cholect50 tool_loc) get
    independent draws. Returns:
      cell_group[(ds, task)]  -> group_id
      group_videos[group_id]  -> np.array of that group's video ids
      cell_nvid[(ds, task)]   -> number of videos (clusters) for that cell
    """
    axis_cells = {(ds, task) for cfg in {**mb.AXES, **mb.AXES_DISPLAY_EXTRA}.values()
                  for ds, task, _k in cfg["cells"]}
    sig: dict[tuple, set] = defaultdict(set)  # (ds, task) -> set(video_ids)
    for (m, ds, task), cell in cells.items():
        if (ds, task) in axis_cells:
            sig[(ds, task)].update(cell["videos"].keys())

    cell_group: dict[tuple, tuple] = {}
    group_videos: dict[tuple, np.ndarray] = {}
    cell_nvid: dict[tuple, int] = {}
    for (ds, task), vids in sig.items():
        gid = (ds, frozenset(vids))          # same dataset + identical video set -> shared
        cell_group[(ds, task)] = gid
        if gid not in group_videos:
            group_videos[gid] = np.array(sorted(vids), dtype=object)
        cell_nvid[(ds, task)] = len(vids)
    return cell_group, group_videos, cell_nvid


def run_bootstrap():
    cells, _vids_by_ds = load_cells()
    cell_group, group_videos, cell_nvid = build_resample_groups(cells)

    # Models (from the Table-2 universe) that actually have per-video data,
    # in the paper's canonical order.
    models_with_data = {k[0] for k in cells}
    models = [m for m in MODEL_ORDER if m in models_with_data]
    all_axes = list(mb.AXES.keys()) + list(mb.AXES_DISPLAY_EXTRA.keys())

    def resample_cell_from_groups(group_draw: dict) -> dict:
        return {ct: group_draw[gid] for ct, gid in cell_group.items()}

    # --- observed (point estimate): each video once ------------------------
    observed_cell = {ct: {v: 1 for v in group_videos[gid]}
                     for ct, gid in cell_group.items()}
    observed_axis = {m: {a: axis_value(cells, m, a, observed_cell) for a in all_axes}
                     for m in models}
    observed_ranks = mean_ranks(observed_axis, mb.RANK_AXES)

    # --- B resamples -------------------------------------------------------
    rng = np.random.default_rng(SEED)
    boot_axis = {a: {m: np.full(N_BOOT, np.nan) for m in models} for a in all_axes}
    boot_meanrank = {m: np.full(N_BOOT, np.nan) for m in models}
    rank1_credit = {m: 0.0 for m in models}

    group_ids = list(group_videos.keys())
    for b in range(N_BOOT):
        # One independent video draw per resampling group; shared across models.
        group_draw = {}
        for gid in group_ids:
            arr = group_videos[gid]
            if len(arr) == 0:
                group_draw[gid] = {}
                continue
            idx = rng.integers(0, len(arr), len(arr))
            group_draw[gid] = dict(Counter(arr[idx].tolist()))
        resample_cell = resample_cell_from_groups(group_draw)

        vals_b = {}
        for m in models:
            vals_b[m] = {a: axis_value(cells, m, a, resample_cell) for a in all_axes}
            for a in all_axes:
                if vals_b[m][a] is not None:
                    boot_axis[a][m][b] = vals_b[m][a]

        mr = mean_ranks(vals_b, mb.RANK_AXES)
        for m, v in mr.items():
            if v is not None:
                boot_meanrank[m][b] = v
        finite = {m: v for m, v in mr.items() if v is not None}
        if finite:
            best = min(finite.values())
            winners = [m for m, v in finite.items() if v == best]
            for m in winners:
                rank1_credit[m] += 1.0 / len(winners)

    return {
        "cells": cells,
        "models": models,
        "all_axes": all_axes,
        "cell_nvid": cell_nvid,
        "observed_axis": observed_axis,
        "observed_ranks": observed_ranks,
        "boot_axis": boot_axis,
        "boot_meanrank": boot_meanrank,
        "rank1_credit": rank1_credit,
    }


def ci95(arr: np.ndarray) -> tuple[float, float]:
    a = arr[np.isfinite(arr)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Pairwise significance
# ---------------------------------------------------------------------------

def pairwise_significance(res: dict) -> list[dict]:
    """For each significance-eligible axis: #1 vs #2 and vs any CI-overlapping
    model, paired-bootstrap two-sided p from sign flips."""
    models = res["models"]
    tests = []
    for axis, cfg in mb.AXES.items():
        if axis in mb.CI_ONLY_AXES:
            continue
        higher = cfg["higher_better"]
        # observed ranking of models on this axis
        obs = [(m, res["observed_axis"][m][axis]) for m in models
               if res["observed_axis"][m][axis] is not None]
        if len(obs) < 2:
            continue
        obs.sort(key=lambda x: x[1], reverse=higher)
        top_model, top_val = obs[0]
        top_ci = ci95(res["boot_axis"][axis][top_model])
        # candidates: the #2, plus any other model whose CI overlaps #1's CI
        candidates = [obs[1][0]]
        for m, _v in obs[2:]:
            lo, hi = ci95(res["boot_axis"][axis][m])
            # CI overlap test (works for both directions)
            if hi >= top_ci[0] and top_ci[1] >= lo:
                candidates.append(m)
        top_boot = res["boot_axis"][axis][top_model]
        for cand in candidates:
            cand_boot = res["boot_axis"][axis][cand]
            mask = np.isfinite(top_boot) & np.isfinite(cand_boot)
            diff = (top_boot - cand_boot)[mask] if higher else (cand_boot - top_boot)[mask]
            if diff.size == 0:
                continue
            obs_diff = (top_val - res["observed_axis"][cand][axis]) * (1 if higher else -1)
            sign = 1.0 if obs_diff > 0 else (-1.0 if obs_diff < 0 else 0.0)
            # fraction of resamples whose sign is opposite to observed (ties=half)
            opp = np.mean((np.sign(diff) == -sign) + 0.5 * (diff == 0)) if sign != 0 else 0.5
            p = min(1.0, 2.0 * float(opp))
            tests.append({
                "axis": axis, "axis_label": cfg["label"],
                "model_1": top_model, "model_2": cand,
                "obs_diff": float(obs_diff), "p": p,
            })
    # BH-FDR across all collected pairwise tests
    bh = benjamini_hochberg([t["p"] for t in tests])
    for t, adj in zip(tests, bh):
        t["p_adj"] = adj["p_adj"]
        t["reject"] = adj["reject"]
    return tests


# ---------------------------------------------------------------------------
# Reporting + serialization
# ---------------------------------------------------------------------------

def summarize_and_save(res: dict):
    models = res["models"]
    all_axes = res["all_axes"]

    # Per (model, axis) point + CI.
    axis_summary = {}
    for a in all_axes:
        axis_summary[a] = {}
        for m in models:
            pt = res["observed_axis"][m][a]
            lo, hi = ci95(res["boot_axis"][a][m])
            axis_summary[a][m] = {"point": pt, "ci_lo": lo, "ci_hi": hi}

    # Ranking summary.
    rank_summary = {}
    for m in models:
        lo, hi = ci95(res["boot_meanrank"][m])
        rank_summary[m] = {
            "observed_mean_rank": res["observed_ranks"].get(m),
            "mean_rank_ci_lo": lo, "mean_rank_ci_hi": hi,
            "p_rank1": res["rank1_credit"][m] / N_BOOT,
        }
    # ordinal-rank distribution across resamples for the top models
    order_by_obs = sorted(
        [m for m in models if res["observed_ranks"].get(m) is not None],
        key=lambda m: res["observed_ranks"][m])
    top_models = order_by_obs[:3]
    # per resample, ordinal position of each model
    B = N_BOOT
    ordinal_hist = {m: Counter() for m in top_models}
    mr_matrix = {m: res["boot_meanrank"][m] for m in models}
    for b in range(B):
        col = [(m, mr_matrix[m][b]) for m in models if np.isfinite(mr_matrix[m][b])]
        col.sort(key=lambda x: x[1])
        pos = {m: i + 1 for i, (m, _) in enumerate(col)}
        for m in top_models:
            if m in pos:
                ordinal_hist[m][pos[m]] += 1

    pairwise = pairwise_significance(res)

    # ---------------- console report ----------------
    print("\n" + "=" * 92)
    print("VIDEO-CLUSTERED BOOTSTRAP  (B=%d, seed=%d)  —  Stage-1 no_tool leaderboard" % (N_BOOT, SEED))
    print("=" * 92)

    cell_nvid = res["cell_nvid"]
    # An axis is CI-only when it has a single cell (single dataset/task) whose
    # video-cluster count is below the significance threshold.
    def axis_cells(a):
        return {**mb.AXES, **mb.AXES_DISPLAY_EXTRA}[a]["cells"]
    ci_only_axes = {a for a in mb.AXES
                    if len(mb.AXES[a]["cells"]) == 1
                    and cell_nvid.get(mb.AXES[a]["cells"][0][:2], 0) < MIN_VIDEOS_FOR_SIGNIFICANCE}

    print("\nVideos per axis cell (cluster counts):")
    seen = set()
    for a in all_axes:
        for ds, task, _k in axis_cells(a):
            if (ds, task) in seen:
                continue
            seen.add((ds, task))
            n = cell_nvid.get((ds, task), 0)
            flag = "   <-- < %d videos" % MIN_VIDEOS_FOR_SIGNIFICANCE if n < MIN_VIDEOS_FOR_SIGNIFICANCE else ""
            print(f"    {ds+'/'+task:40s} {n:3d}{flag}")

    print("\nPer-axis point estimate with 95%% CI (x100; MAE on 0..4 raw scale):")
    header = f"    {'model':<24}"
    for a in all_axes:
        header += f"{mb.AXES.get(a, mb.AXES_DISPLAY_EXTRA.get(a))['label'][:11]:>18}"
    print(header)
    for m in order_by_obs:
        row = f"    {disp(m):<24}"
        for a in all_axes:
            s = axis_summary[a][m]
            scale = 1.0 if a == "skill_mae" else 100.0
            if s["point"] is None:
                row += f"{'--':>18}"
            else:
                row += f"{s['point']*scale:6.1f}[{s['ci_lo']*scale:4.1f},{s['ci_hi']*scale:4.1f}]".rjust(18)
        print(row)
    for a in sorted(ci_only_axes):
        ds, task, _k = mb.AXES[a]["cells"][0]
        print(f"    [CI-only] {mb.AXES[a]['label']}: only dataset ({ds}) has "
              f"{cell_nvid.get((ds, task), 0)} video(s) "
              f"(< {MIN_VIDEOS_FOR_SIGNIFICANCE}); excluded from significance claims.")

    print("\nRanking — mean column-rank across the 7 axes (lower is better):")
    print(f"    {'model':<24}{'obs mean rank':>15}{'95% CI':>18}{'P(rank 1)':>12}")
    for m in order_by_obs[:8]:
        r = rank_summary[m]
        print(f"    {disp(m):<24}{r['observed_mean_rank']:>15.2f}"
              f"{('[%.2f, %.2f]' % (r['mean_rank_ci_lo'], r['mean_rank_ci_hi'])):>18}"
              f"{r['p_rank1']:>12.3f}")

    print("\nOrdinal-rank distribution across resamples for the top 3 models:")
    for m in top_models:
        h = ordinal_hist[m]
        tot = sum(h.values()) or 1
        dist = "  ".join(f"{k}:{100*h[k]/tot:.0f}%" for k in sorted(h)[:5])
        print(f"    {disp(m):<24} {dist}")

    print("\nPairwise significance (#1 vs #2 / CI-overlapping), paired bootstrap + BH-FDR:")
    print(f"    (CI-only axes excluded: {', '.join(sorted(mb.CI_ONLY_AXES))})")
    if not pairwise:
        print("    (no eligible pairwise tests)")
    for t in sorted(pairwise, key=lambda x: x["p_adj"]):
        star = "SIGNIFICANT" if t["reject"] else "n.s."
        print(f"    {t['axis_label']:<12} {disp(t['model_1']):<22} > {disp(t['model_2']):<22} "
              f"d={t['obs_diff']*100:+6.2f}  p={t['p']:.3f}  p_adj={t['p_adj']:.3f}  {star}")

    # ---------------- verdict ----------------
    best_model = order_by_obs[0]
    best_p1 = rank_summary[best_model]["p_rank1"]
    qwen = "Qwen/Qwen3-VL-32B-Instruct"
    qwen_p1 = rank_summary.get(qwen, {}).get("p_rank1", 0.0)
    qwen_rank = rank_summary.get(qwen, {}).get("observed_mean_rank")
    # count axes where qwen is observed #1 among significance-eligible axes
    sig_axes = [a for a in mb.RANK_AXES if a not in mb.CI_ONLY_AXES]
    qwen_axis_wins = []
    for a in sig_axes:
        obs = [(m, res["observed_axis"][m][a]) for m in models
               if res["observed_axis"][m][a] is not None]
        if obs and max(obs, key=lambda x: x[1])[0] == qwen:
            qwen_axis_wins.append(mb.AXES[a]["label"])

    print("\n" + "-" * 92)
    print("VERDICT on 'Qwen3-VL-32B is the strongest':")
    if best_model == qwen and qwen_p1 >= 0.9:
        verdict = (f"SUPPORTED — Qwen3-VL-32B has the best observed mean rank "
                   f"({qwen_rank:.2f}) and is rank 1 in {qwen_p1*100:.0f}% of resamples.")
    elif best_model == qwen and qwen_p1 >= 0.5:
        verdict = (f"PARTIALLY SUPPORTED — Qwen3-VL-32B has the best observed mean rank "
                   f"({qwen_rank:.2f}) but is rank 1 in only {qwen_p1*100:.0f}% of resamples; "
                   f"soften to 'among the strongest'.")
    else:
        verdict = (f"NOT ROBUSTLY SUPPORTED — best observed model is {disp(best_model)} "
                   f"(P(rank1)={best_p1*100:.0f}%); Qwen3-VL-32B P(rank1)={qwen_p1*100:.0f}%. "
                   f"Soften to 'among the strongest'.")
    print("  " + verdict)
    print(f"  Qwen3-VL-32B is the single best model on {len(qwen_axis_wins)}/{len(sig_axes)} "
          f"significance-eligible axes: {', '.join(qwen_axis_wins) or '(none)'}.")
    print("-" * 92)

    # ---------------- serialize ----------------
    out = {
        "config": {"n_boot": N_BOOT, "seed": SEED,
                   "min_videos_for_significance": MIN_VIDEOS_FOR_SIGNIFICANCE,
                   "ci_only_axes": sorted(ci_only_axes),
                   "rank_axes": mb.RANK_AXES},
        "video_counts_per_axis_cell": {f"{ds}/{task}": n
                                       for (ds, task), n in sorted(cell_nvid.items())},
        "axis_labels": {a: (mb.AXES.get(a, mb.AXES_DISPLAY_EXTRA.get(a)))["label"]
                        for a in all_axes},
        "per_axis": {
            a: {disp(m): axis_summary[a][m] for m in models} for a in all_axes
        },
        "ranking": {disp(m): rank_summary[m] for m in models},
        "ordinal_rank_distribution": {
            disp(m): {int(k): int(v) for k, v in ordinal_hist[m].items()} for m in top_models
        },
        "pairwise_significance": [
            {**t, "model_1": disp(t["model_1"]), "model_2": disp(t["model_2"])}
            for t in pairwise
        ],
        "verdict": verdict,
        "qwen_axis_wins": qwen_axis_wins,
    }
    with OUT_PATH.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


def main():
    if not PER_VIDEO_PATH.is_file():
        print(f"Missing {PER_VIDEO_PATH}; run compute_per_video_scores.py first.")
        sys.exit(1)
    res = run_bootstrap()
    summarize_and_save(res)


if __name__ == "__main__":
    main()
