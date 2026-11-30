#!/usr/bin/env python3
"""Materialize SurgKnowBench-Hard from the released episode-id list.

SurgKnowBench-Hard (952 episodes) was selected once, from Stage I panel scores
(``scripts/build_stage1_hard_subset.py`` + ``scripts/build_final_hard_subset.py``,
documented in ``docs/hard_subset_construction.md``). Users do not re-run that
selection: the selected ids are released in ``data/splits/surgknowbench_hard_ids.jsonl``
and this script copies the matching records out of the full test files that the
preprocessing scripts produce.

Input  (built by ``scripts/preprocess/preprocess_*.py``)::

    {data_path}/{dataset}/test/{task}.jsonl

Output::

    {data_path}/{dataset}/test/{task}_hard.jsonl

Records are written in id-list order, byte-for-byte as they appear in the full
test file, so the output can be checked against ``data/manifests/paper-hard.jsonl``
with ``--verify``.

HeiChole skill: the hard ``skill_assessment`` file pools the whole-video,
Calot-phase and dissection-phase segments (12 each). The segment records live in
``calot_skill_assessment.jsonl`` / ``dissection_skill_assessment.jsonl`` and are
re-labelled ``metadata.task = "skill_assessment"``, exactly as in the paper run.

Usage::

    python scripts/build_hard_from_ids.py --data-path data --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IDS = REPO_ROOT / "data" / "splits" / "surgknowbench_hard_ids.jsonl"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifests" / "paper-hard.jsonl"

# Extra full-test files searched for a hard (dataset, task) pair, in addition
# to {task}.jsonl itself.
EXTRA_SOURCES = {
    ("heichole", "skill_assessment"): (
        "calot_skill_assessment",
        "dissection_skill_assessment",
    ),
}


def _load_ids(path: Path) -> "OrderedDict[tuple[str, str], list[str]]":
    groups: "OrderedDict[tuple[str, str], list[str]]" = OrderedDict()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        groups.setdefault((row["dataset"], row["task"]), []).append(row["id"])
    return groups


def _index_full(data_path: Path, dataset: str, task: str) -> dict[str, str]:
    """Map id -> raw JSONL line for every full-test file that can hold the pair."""
    index: dict[str, str] = {}
    for source_task in (task, *EXTRA_SOURCES.get((dataset, task), ())):
        path = data_path / dataset / "test" / f"{source_task}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Build the full test split first "
                f"(see docs/reproduce.md, 'Build SurgKnowBench')."
            )
        with path.open() as fh:
            for line in fh:
                if line.strip():
                    rid = json.loads(line)["id"]
                    index.setdefault(rid, line.rstrip("\n"))
    return index


def _as_hard_line(line: str, task: str) -> str:
    record = json.loads(line)
    if record.get("metadata", {}).get("task") == task:
        return line
    # Segment skill records: relabel the task in place, keeping key order.
    record["metadata"]["task"] = task
    return json.dumps(record)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", type=Path, default=Path("data"))
    parser.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--verify", action="store_true", help="Compare outputs with the paper's SHA-256 manifest")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    expected = {}
    if args.verify:
        for line in args.manifest.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                expected[Path(row["path"]).name] = row

    failures = 0
    total = 0
    for (dataset, task), ids in _load_ids(args.ids).items():
        index = _index_full(args.data_path, dataset, task)
        missing = [rid for rid in ids if rid not in index]
        if missing:
            print(f"ERROR {dataset}/{task}: {len(missing)} ids not in the full test split, e.g. {missing[:3]}")
            failures += 1
            continue
        out = args.data_path / dataset / "test" / f"{task}_hard.jsonl"
        if out.is_symlink():
            print(f"ERROR {out} is a symlink; refusing to write through it.")
            failures += 1
            continue
        out.write_text("".join(_as_hard_line(index[rid], task) + "\n" for rid in ids))
        total += len(ids)
        status = ""
        if args.verify:
            ref = expected.get(f"{dataset}_{task}_hard.jsonl")
            if ref is None:
                status = "  (no manifest entry)"
            elif _sha256(out) == ref["sha256"]:
                status = "  sha256 OK"
            else:
                status = "  sha256 MISMATCH with the paper file"
                failures += 1
        print(f"{dataset}/{task}: {len(ids)} episodes -> {out}{status}")
    print(f"Wrote {total} hard episodes.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
