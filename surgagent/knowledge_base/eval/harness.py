"""Phase 2 retrieval evaluation harness for the probe-query eval set (#89).

For each probe query in ``probe_queries.jsonl``:

1. Run ``QdrantKnowledgeBase.search()`` with ``top_k=K``.
2. Look up the rank of the gold ``chunk_id`` in the returned results.
3. Compute per-query metrics: hit@1, hit@5, hit@10, reciprocal rank, NDCG@10.

Aggregate metrics broken down by stratification axes (overall, difficulty,
source_type, modality, and the difficulty x source_type cross). Hard
negatives, if present in the eval set, are reported as a sanity column
(``hard_neg_in_top10``) but do not change relevance -- the task is single-gold
ranking.

Usage
-----
::

    python -m surgagent.knowledge_base.eval.harness \\
        --probe-queries surgagent/knowledge_base/data/derived/eval/probe_queries.jsonl \\
        --top-k 10 \\
        --output-dir surgagent/knowledge_base/data/derived/eval/runs/<tag>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase


def _load_probe_queries(
    path: Path, hard_negatives_path: Path | None = None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if hard_negatives_path is not None and hard_negatives_path.exists():
        sidecar: dict[str, list[str]] = {}
        with hard_negatives_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                qid = rec.get("query_id")
                if qid:
                    sidecar[qid] = list(rec.get("hard_negative_ids") or [])
        for row in rows:
            negs = sidecar.get(row.get("query_id"))
            if negs is not None:
                row["hard_negative_ids"] = negs
    return rows


def _ndcg_single_gold(rank: int | None, k: int = 10) -> float:
    if rank is None or rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def _evaluate_query(
    kb: QdrantKnowledgeBase,
    query: dict[str, Any],
    top_k: int,
) -> dict[str, Any]:
    gold_id = query["chunk_id"]
    hard_neg_ids = set(query.get("hard_negative_ids") or [])
    results = kb.search(query["query"], top_k=top_k)
    result_ids = [getattr(unit, "id", None) for unit in results]

    rank: int | None = None
    for idx, rid in enumerate(result_ids, start=1):
        if rid == gold_id:
            rank = idx
            break

    hard_neg_hits = sum(1 for rid in result_ids if rid in hard_neg_ids)

    return {
        "query_id": query["query_id"],
        "chunk_id": gold_id,
        "difficulty": query.get("difficulty"),
        "source_type": query.get("source_type"),
        "source_id": query.get("source_id"),
        "modality": query.get("modality"),
        "knowledge_type": query.get("knowledge_type"),
        "rank": rank,
        "hit@1": int(rank == 1) if rank is not None else 0,
        "hit@5": int(rank is not None and rank <= 5),
        "hit@10": int(rank is not None and rank <= 10),
        "reciprocal_rank": 1.0 / rank if rank is not None else 0.0,
        "ndcg@10": _ndcg_single_gold(rank, k=10),
        "n_hard_neg": len(hard_neg_ids),
        "hard_neg_in_top10": hard_neg_hits,
    }


def _aggregate(per_query: list[dict[str, Any]], group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query:
        key = tuple(row.get(k) for k in group_keys)
        buckets[key].append(row)

    out: list[dict[str, Any]] = []
    for key, rows in sorted(buckets.items(), key=lambda kv: tuple(str(v) for v in kv[0])):
        n = len(rows)
        bucket = {k: v for k, v in zip(group_keys, key)}
        bucket["n_queries"] = n
        bucket["recall@1"] = round(sum(r["hit@1"] for r in rows) / n, 4)
        bucket["recall@5"] = round(sum(r["hit@5"] for r in rows) / n, 4)
        bucket["recall@10"] = round(sum(r["hit@10"] for r in rows) / n, 4)
        bucket["mrr"] = round(sum(r["reciprocal_rank"] for r in rows) / n, 4)
        bucket["ndcg@10"] = round(sum(r["ndcg@10"] for r in rows) / n, 4)
        n_hard = sum(r["n_hard_neg"] for r in rows)
        if n_hard:
            bucket["hard_neg_recall@10"] = round(sum(r["hard_neg_in_top10"] for r in rows) / n_hard, 4)
        out.append(bucket)
    return out


def run_harness(
    *,
    probe_queries_path: Path,
    output_dir: Path,
    top_k: int = 10,
    limit: int | None = None,
    kb: QdrantKnowledgeBase | None = None,
    hard_negatives_path: Path | None = None,
) -> dict[str, Any]:
    queries = _load_probe_queries(probe_queries_path, hard_negatives_path)
    if limit is not None:
        queries = queries[:limit]
    if not queries:
        raise ValueError(f"No probe queries loaded from {probe_queries_path}")

    if kb is None:
        kb = QdrantKnowledgeBase()
    kb_info = kb.info()

    encoder = getattr(kb, "_encoder", None)
    embed_meta = {
        "embed_model_key": getattr(kb, "embed_model_key", None),
        "query_model": getattr(encoder, "model_name", None),
        "dim": getattr(encoder, "dim", None),
        "collection_name": getattr(kb, "collection_name", None),
        "alpha": getattr(kb, "alpha", None),
    }

    per_query: list[dict[str, Any]] = []
    t0 = time.time()
    for i, q in enumerate(queries, start=1):
        per_query.append(_evaluate_query(kb, q, top_k=top_k))
        if i % 50 == 0 or i == len(queries):
            print(f"  evaluated {i}/{len(queries)}  ({i / (time.time() - t0):.1f} q/s)")

    summary = {
        "n_queries": len(per_query),
        "top_k": top_k,
        "kb_info": kb_info,
        "embed_meta": embed_meta,
        "probe_queries_path": str(probe_queries_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall": _aggregate(per_query, ())[0] if per_query else {},
        "by_difficulty": _aggregate(per_query, ("difficulty",)),
        "by_source_type": _aggregate(per_query, ("source_type",)),
        "by_modality": _aggregate(per_query, ("modality",)),
        "by_difficulty_x_source": _aggregate(per_query, ("difficulty", "source_type")),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "per_query.jsonl").open("w", encoding="utf-8") as fh:
        for row in per_query:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print()
    overall = summary["overall"]
    print(
        f"Overall  (n={overall.get('n_queries')})  "
        f"R@1={overall.get('recall@1')}  R@5={overall.get('recall@5')}  "
        f"R@10={overall.get('recall@10')}  MRR={overall.get('mrr')}  "
        f"NDCG@10={overall.get('ndcg@10')}"
    )
    print(f"Wrote: {output_dir / 'summary.json'}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--probe-queries",
        type=Path,
        default=Path(
            "surgagent/knowledge_base/data/derived/eval/probe_queries.jsonl"
        ),
        help="Path to probe_queries.jsonl produced by probe_queries.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write summary.json and per_query.jsonl.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of results to retrieve per query (default: 10).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Restrict to the first N probe queries (smoke).",
    )
    parser.add_argument(
        "--hard-negatives",
        type=Path,
        default=Path(
            "surgagent/knowledge_base/data/derived/eval/hard_negatives.jsonl"
        ),
        help="Optional sidecar with hard negative ids per query (created by hard_negatives.py).",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Qdrant collection name (default: QdrantKnowledgeBase default).",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=None,
        help="KB index directory (contains bm25_tokens.json and embedded Qdrant storage).",
    )
    parser.add_argument(
        "--qdrant-url",
        default=None,
        help="Remote Qdrant URL; if set, overrides embedded-mode path.",
    )
    parser.add_argument(
        "--embed-model-key",
        default=None,
        help=(
            "Registry key from configs/kb/embedding_models.yaml. Forces the "
            "query-side encoder to match the model that produced the indexed "
            "vectors -- required for a valid cross-model ablation (#83)."
        ),
    )
    parser.add_argument(
        "--embed-model-config",
        default=None,
        help="Override path to the embedding registry YAML.",
    )
    parser.add_argument(
        "--remote-endpoint",
        default=None,
        help=(
            "Route query-side embeddings through a hosted server (see "
            "scripts/embed_server.py) instead of loading the model locally."
        ),
    )
    parser.add_argument(
        "--remote-api-key-env",
        default=None,
        help="Env var holding the Bearer token for --remote-endpoint.",
    )
    args = parser.parse_args(argv)

    if not args.probe_queries.exists():
        parser.error(f"Probe queries file not found: {args.probe_queries}")

    import os as _os

    remote_api_key = (
        _os.environ.get(args.remote_api_key_env)
        if args.remote_api_key_env
        else None
    )

    kb = None
    if (
        args.collection
        or args.index_path
        or args.qdrant_url
        or args.embed_model_key
        or args.remote_endpoint
    ):
        kb_cfg: dict[str, Any] = {}
        if args.collection:
            kb_cfg["collection_name"] = args.collection
        if args.index_path is not None:
            kb_cfg["index_path"] = str(args.index_path)
        if args.qdrant_url:
            kb_cfg["url"] = args.qdrant_url
        if args.embed_model_key:
            kb_cfg["embed_model_key"] = args.embed_model_key
        if args.embed_model_config:
            kb_cfg["embed_model_config"] = args.embed_model_config
        if args.remote_endpoint:
            kb_cfg["remote_endpoint"] = args.remote_endpoint
        if remote_api_key:
            kb_cfg["remote_api_key"] = remote_api_key
        kb = QdrantKnowledgeBase(config=kb_cfg)

    run_harness(
        probe_queries_path=args.probe_queries,
        output_dir=args.output_dir,
        top_k=args.top_k,
        limit=args.limit,
        kb=kb,
        hard_negatives_path=args.hard_negatives if args.hard_negatives.exists() else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
