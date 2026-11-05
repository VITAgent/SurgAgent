#!/usr/bin/env python3
"""Build the train/validation split for the self-evolving-agent runs.

Reads configs/splits/evolution_v1.yaml and leakage_exclusions_v1.yaml and writes,
for each of the 15 catalogue tasks:

    data/<ds>/train/<task>.jsonl       experience stream: the original train file
                                       minus the validation operations and minus
                                       the leaking cases/clips
    data/<ds>/val/<task>.jsonl         the questions a proposal is judged on

The untouched original train file lives at train/<task>_orig.jsonl and is what
this script reads; the first run renames it there if it has not been already.

One AgentState serves every task, so a task with no validation is a place the
gate cannot see damage. Signal tasks (>=10 withheld operations) answer "does
this help"; guard tasks (1-5) only answer "did this break anything", which needs
coverage rather than power.

Deterministic: same manifest, same seed, same bytes out.

The validation file holds exactly the questions the gate runs, not every record
of the withheld operations -- the rest of those records are neither trained on
nor scored, they are simply out of reach so that validation footage stays
unseen. Questions are drawn to match the train answer distribution and spread
round-robin over the withheld operations, so no single operation dominates and a
MetaAction that merely memorises one cannot carry the vote.

Usage:  python scripts/build_evolution_split.py [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys

MANIFEST = pathlib.Path("configs/splits/evolution_v1.yaml")
EXCLUSIONS = pathlib.Path("configs/splits/leakage_exclusions_v1.yaml")
DATA = pathlib.Path("data")

TASKS = [
    ("autolaparo", "phase_recognition"), ("autolaparo", "tool_detection"),
    ("cataracts", "tool_detection"), ("cholec80", "phase_recognition"),
    ("cholec80-CVS", "cvs_assessment"), ("cholect50", "tool_detection"),
    ("cholect50", "tool_localization"), ("cholect50", "triplet_detection"),
    ("grasp", "phase_recognition"), ("grasp", "tool_detection"),
    ("heichole", "action_recognition"), ("heichole", "skill_assessment"),
    ("multibypass140", "phase_recognition"), ("pitvis", "phase_recognition"),
    ("pitvis", "tool_detection"),
]
CHOLEC_FAMILY = {"cholec80", "cholec80-CVS", "cholect50"}


def load_yaml(path: pathlib.Path) -> dict:
    try:
        import yaml
    except ImportError:
        print("pyyaml is required: pip install pyyaml", file=sys.stderr)
        raise SystemExit(1)
    return yaml.safe_load(path.read_text())


def case_number(video_id: str) -> int:
    return int(re.sub(r"\D", "", video_id))


def answer_key(record: dict) -> str:
    """A hashable stand-in for the answer, used only for stratification."""
    a = record.get("answer")
    if isinstance(a, dict):
        return str(sorted(a.items()))
    if isinstance(a, list):
        return ",".join(sorted(map(str, a)))
    return str(a)


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: pathlib.Path, records: list[dict], dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_membership(manifest: dict, exclusions: dict):
    """Return (val_ids, excluded_cases, excluded_clips) keyed for lookup."""
    vo = manifest["val_operations"]
    cf = vo["cholec_family"]
    chole_val = set(cf["A"]) | set(cf["B"]) | set(cf["C"])
    per_dataset = {}
    clip_val = set()
    for dataset, entry in vo.items():
        if dataset == "cholec_family":
            continue
        if dataset == "autolaparo_task3_clips":
            clip_val = set().union(*map(set, entry))
            continue
        # a dict here means the operations are stratified (multibypass by centre)
        per_dataset[dataset] = (set().union(*map(set, entry.values()))
                                if isinstance(entry, dict) else set(entry))
    excluded_cases = {e["case"] for e in exclusions["exclude_cholec_cases"]}
    clips = exclusions["exclude_autolaparo_task3_clips"]
    excluded_clips = set(clips["block"]) | set(clips["scattered"])
    return chole_val, per_dataset, excluded_cases, excluded_clips, clip_val


def assign(dataset, task, video_id, chole_val, per_dataset, excluded_cases, excluded_clips,
           clip_val):
    if dataset in CHOLEC_FAMILY:
        n = case_number(video_id)
        if n in excluded_cases:
            return "excluded"
        return "val" if n in chole_val else "train"
    if dataset == "autolaparo" and task == "tool_detection":
        if video_id in excluded_clips:
            return "excluded"
        return "val" if video_id in clip_val else "train"
    return "val" if video_id in per_dataset.get(dataset, set()) else "train"


def pick_questions(val_records, train_records, n_questions, seed):
    """Draw n_questions from val_records, ordered so any prefix is usable.

    Written to be read prefix-first: the caller decides how many of these to
    actually run, and can raise that number later without rebuilding the split.
    Each step takes the label furthest behind the train answer mix, and inside
    that label the withheld operation asked least often so far, so the first 50
    are as balanced as the first 200.
    """
    if n_questions >= len(val_records):
        n_questions = len(val_records)
    rng = random.Random(seed)

    train_mix = collections.Counter(answer_key(r) for r in train_records)
    total = sum(train_mix.values()) or 1
    share = {label: count / total for label, count in train_mix.items()}

    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in val_records:
        pool[answer_key(r)][r["metadata"]["video_id"]].append(r)
    for by_op in pool.values():
        for records in by_op.values():
            rng.shuffle(records)

    taken = collections.Counter()          # per label
    asked = collections.Counter()          # per operation
    order = {label: rng.random() for label in pool}   # deterministic tie-break
    picked = []
    while len(picked) < n_questions:
        live = [label for label, by_op in pool.items() if any(by_op.values())]
        if not live:
            break
        # largest deficit against the train mix, applied one question at a time
        label = max(live, key=lambda l: (share.get(l, 0) * (len(picked) + 1) - taken[l],
                                         order[l]))
        by_op = pool[label]
        op = min((o for o, rs in by_op.items() if rs), key=lambda o: (asked[o], o))
        picked.append(by_op[op].pop())
        taken[label] += 1
        asked[op] += 1
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="report counts, write nothing")
    args = ap.parse_args()

    manifest, exclusions = load_yaml(MANIFEST), load_yaml(EXCLUSIONS)
    seed = manifest["seed"]
    chole_val, per_dataset, excluded_cases, excluded_clips, clip_val = build_membership(
        manifest, exclusions)

    n_questions = {}
    for tier, names in manifest["gate"]["tiers"].items():
        for name in names:
            n_questions[tuple(name.split("/"))] = manifest["gate"]["questions"][tier]
    tier_of = {tuple(name.split("/")): tier
               for tier, names in manifest["gate"]["tiers"].items() for name in names}
    transfer_only = {tuple(e["task"].split("/")) for e in manifest.get("transfer_only", [])}

    header = (f"{'dataset · task':38s} {'tier':>8s} | {'tr op':>5s} {'va op':>5s} | "
              f"{'train':>7s} {'val':>4s}")
    print(header)
    print("-" * len(header))
    totals = collections.Counter()
    for dataset, task in TASKS:
        canonical = DATA / dataset / "train" / f"{task}.jsonl"
        orig = DATA / dataset / "train" / f"{task}_orig.jsonl"
        if not orig.exists():
            if args.dry_run:
                orig = canonical                  # nothing renamed on a dry run
            else:
                canonical.rename(orig)
        records = read_jsonl(orig)
        buckets = collections.defaultdict(list)
        ops = collections.defaultdict(set)
        for r in records:
            v = r["metadata"]["video_id"]
            where = assign(dataset, task, v, chole_val, per_dataset,
                           excluded_cases, excluded_clips, clip_val)
            buckets[where].append(r)
            ops[where].add(v)

        tier = "transfer" if (dataset, task) in transfer_only else tier_of.get((dataset, task), "-")
        train = [] if tier == "transfer" else buckets["train"]
        write_jsonl(canonical, train, args.dry_run)
        val = []
        if (dataset, task) in n_questions:
            val = pick_questions(buckets["val"], buckets["train"], n_questions[(dataset, task)], seed)
            write_jsonl(DATA / dataset / "val" / f"{task}.jsonl", val, args.dry_run)

        print(f"{dataset + ' · ' + task:38s} {tier:>8s} | {len(ops['train']) if train else 0:5d} "
              f"{len(ops['val']):5d} | {len(train):7d} {len(val) if val else '-':>4}")
        totals["train"] += len(train)
        totals["val"] += len(val)
        totals["unused"] += len(buckets["val"]) - len(val)
        totals["excluded"] += len(buckets["excluded"]) + (len(buckets["train"]) if not train else 0)

    print("-" * len(header))
    print(f"train {totals['train']}   val {totals['val']}   "
          f"unused (withheld but not asked) {totals['unused']}   "
          f"excluded (leakage) {totals['excluded']}")
    if args.dry_run:
        print("\n(dry run -- nothing written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
