"""Phase 1b hard-negative nomination for the probe-query eval set (#89).

For each probe query, nominate K topically-similar-but-not-relevant chunks
that the retriever should rank BELOW the gold chunk. Random negatives are
trivially separated by any reasonable encoder and produce inflated metrics;
hard negatives stress the ranker.

Strategy (automated, no LLM call)
---------------------------------
For each query:
  1. Run ``kb.search(query, top_k=N)`` with a generous N (default 50).
  2. Drop the gold chunk itself.
  3. Drop chunks from the gold's family: same ``parent_id``, or where the
     gold appears as the parent (i.e. siblings and direct ancestors are too
     close to be "irrelevant").
  4. Drop chunks that share both ``source_id`` AND ``section_heading`` with
     the gold -- same-section neighbours are not reliable negatives.
  5. Take the top K of what remains.

The resulting negatives are "hard" in the retrieval sense: the encoder ranks
them near the gold by similarity, but they were independently judged not to
share the gold's family / section. Future Phase 1c can add an LLM filter to
remove cases where the neighbour is, in fact, also relevant.

Output
------
Sidecar JSONL at ``--output``::

    {"query_id": "q_...__hard", "hard_negative_ids": ["...", "...", ...]}

The harness merges this sidecar with ``probe_queries.jsonl`` at evaluation
time; the original probe-query file is not modified.

Usage
-----
::

    python -m surgagent.knowledge_base.eval.hard_negatives \\
        --probe-queries surgagent/knowledge_base/data/derived/eval/probe_queries.jsonl \\
        --output       surgagent/knowledge_base/data/derived/eval/hard_negatives.jsonl \\
        --top-n 50 --num-negatives 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase


def _load_existing(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = row.get("query_id")
            if qid:
                seen.add(qid)
    return seen


def _load_probe_queries(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _gold_family(kb: QdrantKnowledgeBase, gold_id: str) -> tuple[set[str], dict[str, Any]]:
    """IDs that are too close to the gold to be reliable negatives.

    Includes the gold itself, its parent, and all chunks whose parent is
    the gold (its rationale children, when gold is a recommendation).
    Also returns the gold's payload metadata for the same-section filter.
    """
    family = {gold_id}
    try:
        gold_unit = kb.get(gold_id)
    except KeyError:
        return family, {}
    gold_payload = getattr(gold_unit, "_payload", None) or {}
    if not gold_payload:
        gold_payload = {
            "source_id": getattr(gold_unit, "source_id", None),
            "section_heading": getattr(gold_unit, "section_heading", None),
            "parent_id": gold_unit.parent_id,
        }
    if gold_unit.parent_id:
        family.add(str(gold_unit.parent_id))
    for child in kb.get_children(gold_id, depth=1):
        family.add(child.id)
    return family, gold_payload


def nominate_for_query(
    kb: QdrantKnowledgeBase,
    query: dict[str, Any],
    *,
    top_n: int,
    num_negatives: int,
) -> list[str]:
    gold_id = query["chunk_id"]
    family, gold_payload = _gold_family(kb, gold_id)
    gold_source = gold_payload.get("source_id")
    gold_section = gold_payload.get("section_heading")

    results = kb.search(query["query"], top_k=top_n)
    negatives: list[str] = []
    for unit in results:
        rid = getattr(unit, "id", None)
        if not rid or rid in family:
            continue
        rec = getattr(unit, "_payload", None) or {}
        # Same source AND same section heading: too close to be a clean negative.
        if (
            gold_source
            and gold_section
            and rec.get("source_id") == gold_source
            and rec.get("section_heading") == gold_section
        ):
            continue
        negatives.append(rid)
        if len(negatives) >= num_negatives:
            break
    return negatives


def run(
    *,
    probe_queries_path: Path,
    output_path: Path,
    top_n: int = 50,
    num_negatives: int = 5,
    resume: bool = True,
    limit: int | None = None,
) -> int:
    queries = _load_probe_queries(probe_queries_path)
    if limit is not None:
        queries = queries[:limit]

    seen = _load_existing(output_path) if resume else set()
    if seen:
        print(f"Resuming: {len(seen)} queries already have nominated negatives.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    kb = QdrantKnowledgeBase()

    written = 0
    skipped = 0
    t0 = time.time()
    with output_path.open("a", encoding="utf-8") as fh:
        for i, q in enumerate(queries, start=1):
            qid = q["query_id"]
            if qid in seen:
                skipped += 1
                continue
            negs = nominate_for_query(kb, q, top_n=top_n, num_negatives=num_negatives)
            if not negs:
                print(f"  [!] {qid}: no negatives found within top-{top_n}", file=sys.stderr)
            fh.write(json.dumps({"query_id": qid, "hard_negative_ids": negs}, ensure_ascii=False) + "\n")
            fh.flush()
            written += 1
            if written % 50 == 0:
                rate = written / max(time.time() - t0, 1e-6)
                print(f"  nominated {written}  ({rate:.1f} q/s)")

    print(f"\nDone. wrote {written}, skipped {skipped} (already nominated). Output: {output_path}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--probe-queries",
        type=Path,
        default=Path("surgagent/knowledge_base/data/derived/eval/probe_queries.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("surgagent/knowledge_base/data/derived/eval/hard_negatives.jsonl"),
    )
    parser.add_argument("--top-n", type=int, default=50, help="Retrieve depth for nomination (default 50).")
    parser.add_argument("--num-negatives", type=int, default=5, help="Negatives per query (default 5).")
    parser.add_argument("--no-resume", action="store_true", help="Re-nominate even for queries already in --output.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    if not args.probe_queries.exists():
        parser.error(f"Probe queries file not found: {args.probe_queries}")

    run(
        probe_queries_path=args.probe_queries,
        output_path=args.output,
        top_n=args.top_n,
        num_negatives=args.num_negatives,
        resume=not args.no_resume,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
