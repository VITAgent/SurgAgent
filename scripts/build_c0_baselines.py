"""Compute Random and Majority statistical baseline rows for the C0 full-suite table.

Strategy (decided after inspecting per-(dataset, task) GT distributions):

    Random   — uninformed sampler:
                  * phase_recognition         : uniform 1 class per frame
                  * tool/action/triplet det.  : Bernoulli(p=1/K) per class
                  * cvs / skill (dict)        : per-key uniform over observed value space
                  * tool_localization         : 1 box per frame, uniform class & coords
              Single seed = 42 (large per-(ds,task) sample sizes → low MC variance).

    Majority — GT mode emitter:
                  * phase                     : top-1 phase
                  * tool/action/triplet       : GT label-set mode (may be empty)
                  * cvs / skill               : per-key mode of GT
                  * tool_localization         : 1 box, class = top instrument, coords = GT-mean

Both baselines flow through the SAME ``dispatch_task_metrics`` and the SAME
``axis_values`` aggregation as model rows in ``build_c0_full_suite_summary``.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.evaluator import dispatch_task_metrics  # noqa: E402
from benchmarks.metrics import parse_triplet            # noqa: E402
from scripts.build_c0_full_suite_summary import (       # noqa: E402
    PHASE_DATASETS,
    SKILL_TASKS,
    TOOL_DET_DATASETS,
    axis_values,
    fmt,
)


def _extract_triplet(t) -> tuple[str, str, str] | None:
    """GT triplets may be dicts ``{instrument,verb,target}`` or angle-bracket
    strings like ``"<grasper, grasp, gallbladder>"``. Normalize both."""
    if isinstance(t, dict):
        inst = str(t.get("instrument", "")).strip().lower()
        verb = str(t.get("verb", "")).strip().lower()
        tgt  = str(t.get("target", "")).strip().lower()
        return (inst, verb, tgt) if inst or verb or tgt else None
    if isinstance(t, str):
        inst, verb, tgt = parse_triplet(t)
        return (inst, verb, tgt) if inst or verb or tgt else None
    return None

DATA_ROOT = REPO_ROOT / "data"
SEED = 42
# Multi-seed list used by the colored-summary and breakdown builders to suppress
# small-sample Monte-Carlo noise (notably HeiChole skill, n=12 per sub-task).
# Defined here so both downstream builders share a single source of truth.
RANDOM_SEEDS = [42, 43, 44, 45, 46]

TASK_DATASETS: dict[str, list[str]] = {
    "tool_detection":              TOOL_DET_DATASETS,
    "triplet_detection":           ["cholect50"],
    "tool_localization":           ["cholect50"],
    "phase_recognition":           PHASE_DATASETS,
    "action_recognition":          ["heichole"],
    "cvs_assessment":              ["cholec80-CVS"],
    "skill_assessment":            ["heichole"],
    "calot_skill_assessment":      ["heichole"],
    "dissection_skill_assessment": ["heichole"],
}


# ---------------------------------------------------------------------------
# GT loading
# ---------------------------------------------------------------------------

def load_gts(dataset: str, task: str) -> list:
    p = DATA_ROOT / dataset / "test" / f"{task}.jsonl"
    if not p.exists():
        return []
    out = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line)["answer"])
    return out


# ---------------------------------------------------------------------------
# Random predictor
# ---------------------------------------------------------------------------

def gen_random(task: str, gts: list, rng: random.Random) -> list:
    if task == "phase_recognition":
        labels = sorted({g for g in gts if isinstance(g, str) and g})
        if not labels:
            return list(gts)
        return [rng.choice(labels) for _ in gts]

    if task in ("tool_detection", "action_recognition"):
        # Multi-label: Bernoulli(p=1/K) per class.
        labels = sorted({c for g in gts if isinstance(g, list)
                         for c in g if isinstance(c, str)})
        K = len(labels)
        if K == 0:
            return [[] for _ in gts]
        p = 1.0 / K
        return [[c for c in labels if rng.random() < p] for _ in gts]

    if task == "triplet_detection":
        # Multi-label triplet: Bernoulli(p=1/K) per distinct triplet observed in GT.
        triplets: set[tuple[str, str, str]] = set()
        for g in gts:
            if isinstance(g, list):
                for t in g:
                    parsed = _extract_triplet(t)
                    if parsed is not None:
                        triplets.add(parsed)
        trip_list = sorted(triplets)
        K = len(trip_list)
        if K == 0:
            return [[] for _ in gts]
        p = 1.0 / K
        preds = []
        for _ in gts:
            sel = [
                {"instrument": t[0], "verb": t[1], "target": t[2]}
                for t in trip_list
                if rng.random() < p
            ]
            preds.append(sel)
        return preds

    if task == "cvs_assessment":
        key_vals: dict[str, set] = defaultdict(set)
        for g in gts:
            if isinstance(g, dict):
                for k, v in g.items():
                    key_vals[k].add(v)
        preds = []
        for g in gts:
            if isinstance(g, dict):
                preds.append({
                    k: rng.choice(sorted(key_vals[k], key=str))
                    for k in g if k in key_vals
                })
            else:
                preds.append({})
        return preds

    if task in SKILL_TASKS:
        key_vals: dict[str, set] = defaultdict(set)
        for g in gts:
            if isinstance(g, dict):
                for k, v in g.items():
                    try:
                        key_vals[k].add(int(v))
                    except (ValueError, TypeError):
                        pass
        preds = []
        for g in gts:
            if isinstance(g, dict):
                preds.append({
                    k: rng.choice(sorted(key_vals[k]))
                    for k in g if k in key_vals
                })
            else:
                preds.append({})
        return preds

    if task == "tool_localization":
        insts = sorted({
            str(b.get("instrument", ""))
            for g in gts if isinstance(g, list)
            for b in g if isinstance(b, dict)
        })
        if not insts:
            return [[] for _ in gts]
        preds = []
        for _ in gts:
            preds.append([{
                "instrument": rng.choice(insts),
                "x1": rng.uniform(0.0, 0.7),
                "y1": rng.uniform(0.0, 0.7),
                "w":  rng.uniform(0.05, 0.3),
                "h":  rng.uniform(0.05, 0.3),
            }])
        return preds

    raise ValueError(f"Unknown task: {task}")


# ---------------------------------------------------------------------------
# Majority predictor
# ---------------------------------------------------------------------------

def gen_majority(task: str, gts: list) -> list:
    if task == "phase_recognition":
        ctr = Counter(g for g in gts if isinstance(g, str) and g)
        if not ctr:
            return list(gts)
        mode = ctr.most_common(1)[0][0]
        return [mode] * len(gts)

    if task in ("tool_detection", "action_recognition"):
        ctr = Counter(
            tuple(sorted(g)) if isinstance(g, list) else ()
            for g in gts
        )
        mode_set = list(ctr.most_common(1)[0][0])
        return [list(mode_set) for _ in gts]

    if task == "triplet_detection":
        def freeze(g):
            if not isinstance(g, list):
                return ()
            parsed = []
            for t in g:
                p = _extract_triplet(t)
                if p is not None:
                    parsed.append(p)
            return tuple(sorted(parsed))
        ctr = Counter(freeze(g) for g in gts)
        mode_tuple = ctr.most_common(1)[0][0]
        mode_pred = [
            {"instrument": t[0], "verb": t[1], "target": t[2]}
            for t in mode_tuple
        ]
        return [list(mode_pred) for _ in gts]

    if task == "cvs_assessment":
        key_ctr: dict[str, Counter] = defaultdict(Counter)
        for g in gts:
            if isinstance(g, dict):
                for k, v in g.items():
                    key_ctr[k][str(v)] += 1
        majority = {k: c.most_common(1)[0][0] for k, c in key_ctr.items() if c}
        preds = []
        for g in gts:
            if isinstance(g, dict):
                pred = {}
                for k in g:
                    if k in majority:
                        v = majority[k]
                        try:
                            pred[k] = int(v)
                        except (ValueError, TypeError):
                            pred[k] = v
                preds.append(pred)
            else:
                preds.append({})
        return preds

    if task in SKILL_TASKS:
        key_ctr: dict[str, Counter] = defaultdict(Counter)
        for g in gts:
            if isinstance(g, dict):
                for k, v in g.items():
                    try:
                        key_ctr[k][int(v)] += 1
                    except (ValueError, TypeError):
                        pass
        majority = {k: c.most_common(1)[0][0] for k, c in key_ctr.items() if c}
        preds = []
        for g in gts:
            if isinstance(g, dict):
                preds.append({k: majority[k] for k in g if k in majority})
            else:
                preds.append({})
        return preds

    if task == "tool_localization":
        inst_ctr: Counter = Counter()
        coords: dict[str, list[float]] = {"x1": [], "y1": [], "w": [], "h": []}
        for g in gts:
            if isinstance(g, list):
                for b in g:
                    if isinstance(b, dict):
                        inst_ctr[str(b.get("instrument", ""))] += 1
                        for k in coords:
                            try:
                                coords[k].append(float(b.get(k, 0)))
                            except (ValueError, TypeError):
                                pass
        if not inst_ctr:
            return [[] for _ in gts]
        mode_inst = inst_ctr.most_common(1)[0][0]
        box = {
            "instrument": mode_inst,
            "x1": statistics.mean(coords["x1"]) if coords["x1"] else 0.4,
            "y1": statistics.mean(coords["y1"]) if coords["y1"] else 0.4,
            "w":  statistics.mean(coords["w"])  if coords["w"]  else 0.2,
            "h":  statistics.mean(coords["h"])  if coords["h"]  else 0.2,
        }
        return [[dict(box)] for _ in gts]

    raise ValueError(f"Unknown task: {task}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    rng = random.Random(SEED)
    # baseline -> dataset -> task -> metrics  (mirrors load_per_model output shape)
    results: dict[str, dict[str, dict[str, dict]]] = {
        "random":   defaultdict(dict),
        "majority": defaultdict(dict),
    }

    for task, datasets in TASK_DATASETS.items():
        for ds in datasets:
            gts = load_gts(ds, task)
            if not gts:
                print(f"  [skip] {ds}/{task}: no GT file", file=sys.stderr)
                continue

            r_preds = gen_random(task, gts, rng)
            r_met = dispatch_task_metrics(task, r_preds, gts)

            m_preds = gen_majority(task, gts)
            m_met = dispatch_task_metrics(task, m_preds, gts)

            results["random"][ds][task]   = r_met
            results["majority"][ds][task] = m_met

            print(
                f"  {ds:18s} {task:30s}  "
                f"random_keys={sorted(set(r_met) & {'macro_f1','accuracy','f1@0.5','mean_per_key_accuracy','mean_weighted_kappa','overall_mae'})}  "
                f"n={len(gts)}",
                file=sys.stderr,
            )

    print("\n=== Aggregated axis values ===\n", file=sys.stderr)
    aggregated: dict[str, dict[str, float | None]] = {}
    for name, data in results.items():
        # convert defaultdict back to plain dict (axis_values uses .get)
        data_plain = {ds: dict(tasks) for ds, tasks in data.items()}
        aggregated[name] = axis_values(data_plain)
        print(f"-- {name} --", file=sys.stderr)
        for k, v in aggregated[name].items():
            print(f"   {k}: {v}", file=sys.stderr)

    # ---------------------------------------------------------------- LaTeX
    def cell_str(v, scale=100.0, decimals=1):
        return fmt(v, scale=scale, decimals=decimals)

    rows = []
    for name, disp in (("random", "Random"), ("majority", "Majority")):
        v = aggregated[name]
        cells = [
            disp,
            cell_str(v["tool_det_f1"]),
            cell_str(v["triplet_f1"]),
            cell_str(v["tool_loc_f1"]),
            cell_str(v["phase_acc"]),
            cell_str(v["action_f1"]),
            cell_str(v["cvs_acc"])  + "/" + cell_str(v["cvs_kappa"]),
            cell_str(v["skill_mae"], scale=1.0, decimals=2) + "/" + cell_str(v["skill_kappa"]),
            "--",  # rank: baselines do not participate
        ]
        rows.append(" & ".join(cells) + r" \\")

    print("\n=== LaTeX rows ===")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
