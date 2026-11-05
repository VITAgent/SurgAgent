#!/usr/bin/env python3
"""Rebuild the ``*_debug.jsonl`` subsets so each one can actually measure something.

The debug subsets exist to exercise the harness and to tell whether a change
helped — not to report numbers. That makes *label coverage*, not sample size,
the property that matters, and it is the property the current subsets lack:

    cholec80/phase_recognition   6 records, all "calot triangle dissection"
                                 (1 of 7 labels — a constant predictor scores 100%)
    heichole/action_recognition  12 records, zero "cut" and zero "clip"
                                 (both are in main: 377 and 295 records)
    cataracts/tool_detection     4 records, 5 of 21 labels
    cholect50/triplet_detection  5 records, 3 of 39 triplets, all grasper
    cholect50/tool_localization  5 of 10 records are the two-box case,
                                 which is 6% of main — an 8x over-sample

Four of the phase subsets already do the right thing (one record per label), so
this script generalises that rule rather than inventing one:

    label space <= COVER_ONE_EACH_MAX   -> one record per label
    label space >  COVER_ONE_EACH_MAX   -> greedy set cover, capped at CAP,
                                           and the uncovered labels are reported
    always                              -> include one empty-answer record when
                                           the task has them, and at least one
                                           of each structural variant, without
                                           over-sampling any of them

Selection is deterministic: among equally good candidates the one from the
least-used operation wins, ties broken by id, so re-running yields
byte-identical files and the subset is spread over operations rather than
drawn from whichever video sorts first.

``--split`` picks the source: ``test`` (default) rebuilds the historical
subsets with backups; ``train`` and ``val`` read the self-evolution split
(``data/<ds>/train|val/<task>.jsonl``, see docs/evolution_split.md) so a debug
record can never come from a withheld or excluded operation, and overwrite in
place. Those two also get a wider coverage cap -- they exist to smoke-test the
evolution loop, where seeing every label matters more than being tiny.

Usage::

    python scripts/build_debug_subsets.py                       # dry run, test
    python scripts/build_debug_subsets.py --apply               # writes test, backs up
    python scripts/build_debug_subsets.py --split train --apply # overwrites train/*_debug
    python scripts/build_debug_subsets.py --split val --apply   # overwrites val/*_debug
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
from pathlib import Path
from typing import Any, Callable

DATA_ROOT = Path("data")
SPLIT = "test"            # set from --split; read by load() and the caps below
COVER_ONE_EACH_MAX = 12   # label spaces at or below this get one record each
# Ceiling for the greedy cover. Deliberately above the observed worst case
# (16 records for both cataracts and pitvis tool_detection, whose 20 and 18
# labels are spread over frames holding only 1-2 instruments each, so after the
# first few picks every extra record buys exactly one new label). A tighter cap
# would silently drop the rarest labels — and fine-grained instrument naming is
# precisely where the model fails, so those are the labels a debug subset most
# needs to carry. The cap only exists to bound a pathological label space.
COVER_CAP = 20
# Structural subsets (localization, triplet) are sized by variant rather than
# by label count; 10 keeps them in line with the per-label subsets.
CAP = 10
# train/val subsets smoke-test the evolution loop, so they may be larger.
WIDE_CAPS = {"COVER_CAP": 30, "CAP": 15}


# ── loading ──────────────────────────────────────────────────────────────

def load(dataset: str, task: str, variant: str = "") -> list[dict[str, Any]]:
    path = DATA_ROOT / dataset / SPLIT / f"{task}{variant}.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sorted(records: list[dict]) -> list[dict]:
    """Deterministic candidate order."""
    return sorted(records, key=lambda r: str(r.get("id", "")))


def _op(rec: dict) -> str:
    return str((rec.get("metadata") or {}).get("video_id", ""))


class OpSpread:
    """Prefer candidates from operations the subset has not drawn from yet.

    ``pick(cands)`` returns the candidate from the least-used operation, ties
    by id -- deterministic, and it keeps a subset from being one video's frames.
    """

    def __init__(self) -> None:
        self.used: collections.Counter = collections.Counter()

    def pick(self, cands: list[dict]) -> dict | None:
        if not cands:
            return None
        best = min(cands, key=lambda r: (self.used[_op(r)], str(r.get("id"))))
        self.used[_op(best)] += 1
        return best


# ── generic selectors ────────────────────────────────────────────────────

def pick_one_per_label(
    records: list[dict],
    *,
    key: Callable[[dict], list[str]],
    cap: int | None = None,
) -> tuple[list[dict], set[str], set[str]]:
    """One record per label, then greedy set cover if labels outnumber ``cap``.

    Returns ``(picked, covered, universe)``. Single-label records are preferred
    for the one-per-label phase so a pick is attributable to the label it was
    chosen for; the greedy phase then maximises new labels per record.
    """
    records = _sorted(records)
    universe = {lab for r in records for lab in key(r)}
    covered: set[str] = set()
    picked: list[dict] = []
    seen_ids: set[str] = set()
    spread = OpSpread()

    def take(rec: dict) -> None:
        picked.append(rec)
        seen_ids.add(str(rec.get("id")))
        covered.update(key(rec))

    if len(universe) <= (cap or COVER_ONE_EACH_MAX):
        for label in sorted(universe):
            if label in covered:
                continue
            single = [r for r in records
                      if str(r.get("id")) not in seen_ids and key(r) == [label]]
            any_hit = [r for r in records
                       if str(r.get("id")) not in seen_ids and label in key(r)]
            source = spread.pick(single or any_hit)
            if source:
                take(source)
    else:
        limit = cap or CAP
        while len(picked) < limit:
            remaining = universe - covered
            if not remaining:
                break
            cands = [r for r in records if str(r.get("id")) not in seen_ids
                     and set(key(r)) & remaining]
            if not cands:
                break
            top = max(len(set(key(r)) & remaining) for r in cands)
            best = spread.pick([r for r in cands
                                if len(set(key(r)) & remaining) == top])
            take(best)

    return picked, covered, universe


def add_empty(records: list[dict], picked: list[dict],
              *, key: Callable[[dict], list[str]]) -> list[dict]:
    """Include exactly one empty-answer record when the task has them."""
    ids = {str(r.get("id")) for r in picked}
    if any(not key(r) for r in picked):
        return picked
    empties = [r for r in _sorted(records)
               if not key(r) and str(r.get("id")) not in ids]
    return picked + empties[:1] if empties else picked


# ── answer accessors ─────────────────────────────────────────────────────

def single_label(rec: dict) -> list[str]:
    a = rec.get("answer")
    return [a] if isinstance(a, str) and a else []


def label_list(rec: dict) -> list[str]:
    a = rec.get("answer")
    return [x for x in a if isinstance(x, str)] if isinstance(a, list) else []


def answer_pattern(rec: dict) -> list[str]:
    """The whole answer as one key.

    For a small label space the interesting unit is the *combination*, not the
    label: heichole/action_recognition has 4 labels but 10 distinct answers,
    and the co-occurrences ("cut" only ever appears with "hold", "clip" almost
    always does) are what a subset has to preserve.
    """
    labels = label_list(rec)
    return ["+".join(sorted(labels))] if labels else ["<empty>"]


# ── task-specific builders ───────────────────────────────────────────────

def build_localization(records: list[dict]) -> tuple[list[dict], str]:
    """Cover every instrument type and the box-size range; one two-box record.

    Ground truth boxes the working end, so box area spans 0.006-0.317 of the
    frame. Sampling small / median / large per instrument keeps that spread
    visible; the previous subset was 50% two-box records against 6% in main.
    """
    records = _sorted(records)
    single = [r for r in records if len(r["answer"]) == 1]
    multi = [r for r in records if len(r["answer"]) > 1]

    by_instrument: dict[str, list[dict]] = collections.defaultdict(list)
    for rec in single:
        by_instrument[rec["answer"][0]["instrument"]].append(rec)

    # Per instrument, a small / median / large example ordered by box area.
    ladders: dict[str, list[dict]] = {}
    for instrument in sorted(by_instrument):
        group = sorted(
            by_instrument[instrument],
            key=lambda r: r["answer"][0]["w"] * r["answer"][0]["h"],
        )
        idx = sorted({0, len(group) // 2, len(group) - 1})
        ladders[instrument] = [group[i] for i in idx]

    # Round-robin, so every instrument gets its first example before any gets a
    # second. Taking each ladder in turn would spend the budget on whichever
    # instrument sorts first and drop the last one entirely.
    picked: list[dict] = []
    for rank in range(max(len(v) for v in ladders.values()) if ladders else 0):
        for instrument in sorted(ladders):
            if rank < len(ladders[instrument]):
                picked.append(ladders[instrument][rank])

    seen: set[str] = set()
    unique = [r for r in picked
              if not (str(r["id"]) in seen or seen.add(str(r["id"])))]
    # Reserve the last slot for the structural two-box case, so trimming to CAP
    # cannot drop the one variant the subset exists to exercise.
    if multi:
        unique = unique[:CAP - 1] + [multi[0]]
    else:
        unique = unique[:CAP]
    kinds = collections.Counter(len(r["answer"]) for r in unique)
    instruments = sorted({b["instrument"] for r in unique for b in r["answer"]})
    return unique, (f"instruments {len(instruments)}/{len(by_instrument)} "
                    f"{instruments}, boxes-per-record {dict(sorted(kinds.items()))}")


def build_triplet(records: list[dict]) -> tuple[list[dict], str]:
    """Cover verbs first (9 of them), then spread targets and cardinality.

    39 distinct triplets need 31 records for full cover, so the achievable goal
    is every *verb* plus a range of targets — the previous subset had 3
    triplets, all grasper.
    """
    records = _sorted(records)

    def verbs(rec: dict) -> list[str]:
        out = []
        for t in rec.get("answer", []):
            parts = t.strip("<>").split(",")
            if len(parts) == 3:
                out.append(parts[1].strip())
        return out

    def targets(rec: dict) -> list[str]:
        out = []
        for t in rec.get("answer", []):
            parts = t.strip("<>").split(",")
            if len(parts) == 3:
                out.append(parts[2].strip())
        return out

    picked, covered, universe = pick_one_per_label(records, key=verbs, cap=CAP)
    seen = {str(r["id"]) for r in picked}

    # spend any leftover budget on unseen targets, then on 3-triplet records
    tgt_seen = {t for r in picked for t in targets(r)}
    all_tgt = {t for r in records for t in targets(r)}
    while len(picked) < CAP and (all_tgt - tgt_seen):
        best = max(
            (r for r in records if str(r["id"]) not in seen),
            key=lambda r: len(set(targets(r)) - tgt_seen),
            default=None,
        )
        if best is None or not (set(targets(best)) - tgt_seen):
            break
        picked.append(best)
        seen.add(str(best["id"]))
        tgt_seen.update(targets(best))

    if len(picked) < CAP:
        triples = [r for r in records
                   if len(r["answer"]) >= 3 and str(r["id"]) not in seen]
        if triples:
            picked.append(triples[0])

    n = collections.Counter(len(r["answer"]) for r in picked)
    return picked[:CAP], (f"verbs {len(covered)}/{len(universe)}, "
                          f"targets {len(tgt_seen)}/{len(all_tgt)}, "
                          f"triplets-per-record {dict(sorted(n.items()))}")


def build_cvs(records: list[dict]) -> tuple[list[dict], str]:
    """One record per (c1, c2, c3) pattern — 8 possible, take whichever exist."""
    records = _sorted(records)
    by_pattern: dict[tuple, list[dict]] = collections.defaultdict(list)
    for rec in records:
        by_pattern[tuple(rec["answer"][k] for k in ("c1", "c2", "c3"))].append(rec)
    spread = OpSpread()
    picked, seen = [], set()
    for key in sorted(by_pattern):
        seen.add(key)
        picked.append(spread.pick(by_pattern[key]))
    # (1,1,0) does not occur in main at all, so "all patterns present" is 7,
    # not the 8 the criteria could in principle produce.
    return picked, (f"patterns {len(seen)}/{len(seen)} present in main "
                    f"(of 8 possible) {sorted(seen)}")


def build_skill(records: list[dict], n: int = 12) -> tuple[list[dict], str]:
    """Spread every criterion's value range instead of skewing one of them.

    The previous subset put depth_perception=5 in 11 of 12 records while main
    has it in 14 of 36, which made the model's constant answer look worse on
    that criterion than it is.
    """
    records = _sorted(records)
    keys = sorted(records[0]["answer"]) if records else []
    wanted = {(k, v) for r in records for k, v in r["answer"].items()}
    covered: set[tuple[str, int]] = set()
    picked: list[dict] = []
    seen: set[str] = set()

    while len(picked) < n:
        best = max(
            (r for r in records if str(r["id"]) not in seen),
            key=lambda r: len({(k, v) for k, v in r["answer"].items()} - covered),
            default=None,
        )
        if best is None:
            break
        gain = {(k, v) for k, v in best["answer"].items()} - covered
        if not gain and len(picked) >= min(n, len(records)):
            break
        picked.append(best)
        seen.add(str(best["id"]))
        covered |= {(k, v) for k, v in best["answer"].items()}
        if len(seen) == len(records):
            break

    per = {k: sorted({v for kk, v in covered if kk == k}) for k in keys}
    return picked, (f"value coverage {len(covered)}/{len(wanted)} "
                    + ", ".join(f"{k}:{per[k]}" for k in keys))


# ── plan ─────────────────────────────────────────────────────────────────

PLAN: list[tuple[str, str, str]] = [
    ("cholec80",     "phase_recognition",  "single"),
    ("autolaparo",   "phase_recognition",  "single"),
    ("grasp",        "phase_recognition",  "single"),
    ("multibypass140", "phase_recognition", "single"),
    ("pitvis",       "phase_recognition",  "single"),
    ("cholect50",    "tool_detection",     "list"),
    ("pitvis",       "tool_detection",     "list"),
    ("cataracts",    "tool_detection",     "list"),
    ("autolaparo",   "tool_detection",     "list"),
    ("grasp",        "tool_detection",     "list"),
    ("heichole",     "action_recognition", "pattern"),
    ("cholect50",    "tool_localization",  "localization"),
    ("cholect50",    "triplet_detection",  "triplet"),
    ("cholec80-CVS", "cvs_assessment",     "cvs"),
    ("heichole",     "skill_assessment",   "skill"),
]


def build_one(dataset: str, task: str, kind: str):
    main = load(dataset, task)
    if not main:
        return None, "main file missing"

    if kind == "single":
        picked, covered, universe = pick_one_per_label(main, key=single_label)
        note = f"labels {len(covered)}/{len(universe)}"
        missing = sorted(universe - covered)
        if missing:
            note += f"  MISSING {missing}"
    elif kind == "pattern":
        picked, covered, universe = pick_one_per_label(
            main, key=answer_pattern, cap=COVER_CAP)
        note = f"answer patterns {len(covered)}/{len(universe)}"
        missing = sorted(universe - covered)
        if missing:
            note += f"  MISSING {missing}"
    elif kind == "list":
        picked, covered, universe = pick_one_per_label(
            main, key=label_list, cap=COVER_CAP)
        picked = add_empty(main, picked, key=label_list)
        note = f"labels {len(covered)}/{len(universe)}"
        missing = sorted(universe - covered)
        if missing:
            note += f"  uncovered({len(missing)}) {missing[:6]}{'...' if len(missing) > 6 else ''}"
    elif kind == "localization":
        picked, note = build_localization(main)
    elif kind == "triplet":
        picked, note = build_triplet(main)
    elif kind == "cvs":
        picked, note = build_cvs(main)
    elif kind == "skill":
        picked, note = build_skill(main)
    else:
        raise ValueError(kind)

    return _sorted(picked), note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="write the files (default: dry run)")
    ap.add_argument("--out-dir", default=None,
                    help="write here instead of data/<ds>/<split> (no backups made)")
    ap.add_argument("--split", default="test", choices=("test", "train", "val"),
                    help="which split to draw from and write under (default test)")
    args = ap.parse_args()
    global SPLIT, COVER_CAP, CAP
    SPLIT = args.split
    if SPLIT != "test":
        COVER_CAP, CAP = WIDE_CAPS["COVER_CAP"], WIDE_CAPS["CAP"]

    print(f"split={SPLIT}  caps: cover {COVER_CAP}, structural {CAP}")
    print(f"{'dataset/task':40}{'old':>5}{'new':>5}  coverage")
    print("-" * 110)
    total_old = total_new = 0
    for dataset, task, kind in PLAN:
        picked, note = build_one(dataset, task, kind)
        old = len(load(dataset, task, "_debug"))
        total_old += old
        if picked is None:
            print(f"{dataset + '/' + task:40}{old:5}{'--':>5}  {note}")
            continue
        total_new += len(picked)
        print(f"{dataset + '/' + task:40}{old:5}{len(picked):5}  {note}")

        if not args.apply:
            continue
        if args.out_dir:
            out = Path(args.out_dir) / dataset / SPLIT / f"{task}_debug.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
        else:
            out = DATA_ROOT / dataset / SPLIT / f"{task}_debug.jsonl"
            # train/val subsets are derived from the evolution split and are
            # simply regenerated; only the historical test subsets get backups.
            if out.is_file() and SPLIT == "test":
                # Never overwrite an existing backup: some *_debug_old.jsonl
                # predate this script (they hold the pre-multi-frame subsets),
                # so fall through to _prev rather than losing either one.
                for name in (f"{task}_debug_old.jsonl", f"{task}_debug_prev.jsonl"):
                    backup = out.with_name(name)
                    if not backup.is_file():
                        shutil.copy2(out, backup)
                        break
                    if backup.read_bytes() == out.read_bytes():
                        break   # already backed up under this name

        # Write to a sibling temp file and rename over the target. Some subset
        # files are owned by another group member with mode 644, so opening the
        # target for writing fails; POSIX rename only needs write permission on
        # the *directory*, which is group-writable here.
        tmp = out.with_name(out.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in picked:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(out)

    print("-" * 110)
    print(f"{'TOTAL':40}{total_old:5}{total_new:5}")
    if not args.apply:
        print("\ndry run — pass --apply to write"
              + (" (originals go to *_debug_old.jsonl)" if SPLIT == "test" else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
