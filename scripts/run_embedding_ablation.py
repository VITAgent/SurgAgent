"""Embedding-model ablation sweep for the KB eval set (#83).

For each requested registry key from ``configs/kb/embedding_models.yaml``:

1. Re-embed every Stage-4 source with that model
   (-> ``kb_v2/ablation/<key>/stage5/<source>/embeddings.npy``).
2. Merge per-source embeddings and items.
3. Build a dedicated Qdrant collection in
   ``kb_v2/ablation/<key>/output/index/qdrant`` (embedded mode).
4. Run the harness against that collection with the matching query-side
   encoder (registry spec) and write per-run artefacts to
   ``kb_v2/ablation/<key>/eval/{summary.json,per_query.jsonl}``.
5. After the loop, write a comparison table ``ablation_summary.md`` +
   ``ablation_summary.json`` under ``kb_v2/ablation/``.

This script does NOT touch the baseline MedCPT collection or the shared
probe-query / hard-negative sidecars -- those are treated as read-only inputs.

Usage
-----
Smoke (one small model, no harness)::

    python scripts/run_embedding_ablation.py --models all-mpnet-base-v2 --skip-harness

Full sweep::

    python scripts/run_embedding_ablation.py \\
        --models medcpt bge-large-en-v1.5 e5-large-v2 gte-large \\
        --probe-queries surgagent/knowledge_base/data/derived/eval/probe_queries.jsonl \\
        --hard-negatives surgagent/knowledge_base/data/derived/eval/hard_negatives.jsonl

Pass ``--only-table`` to regenerate ``ablation_summary.md`` from existing
per-key ``summary.json`` files without re-embedding.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from surgagent.knowledge_base.ingest._paths import KB_V2_ROOT, kb_v2_stage_dir
from surgagent.knowledge_base.ingest.embed import run_embedding
from surgagent.knowledge_base.ingest.embed_registry import (
    EmbeddingModelSpec,
    load_registry,
)
from surgagent.knowledge_base.ingest.index import build_index


_SAFE_KEY_RE = re.compile(r"[^a-zA-Z0-9_]+")


def _sanitize_key(key: str) -> str:
    return _SAFE_KEY_RE.sub("_", key).strip("_")


def ablation_root() -> Path:
    return KB_V2_ROOT / "ablation"


def _model_dir(key: str) -> Path:
    return ablation_root() / _sanitize_key(key)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Stage 5: re-embed every source with one model
# ---------------------------------------------------------------------------


def run_per_model_embedding(
    *,
    key: str,
    spec: EmbeddingModelSpec,
    stage4_root: Path,
    out_root: Path,
    batch_size: int,
    device: str | None,
    table_text_mode: str,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Re-embed each Stage-4 source under a per-model stage5 directory."""
    from surgagent.knowledge_base.ingest.purge import purge_records

    sources: list[dict[str, Any]] = []
    for source_dir in sorted(d for d in stage4_root.iterdir() if d.is_dir()):
        chunks_path = source_dir / "chunks.jsonl"
        if not chunks_path.exists():
            continue

        per_source_out = out_root / source_dir.name
        per_source_out.mkdir(parents=True, exist_ok=True)
        items_path = per_source_out / "items.jsonl"

        rows = _read_jsonl(chunks_path)
        deduplicate = source_dir.name != "cholect50_case_library"
        purged = purge_records(rows, deduplicate=deduplicate)
        _write_jsonl(items_path, purged)

        print(f"  [{key}] source={source_dir.name} items={len(purged)}")
        embeddings, item_ids = run_embedding(
            input_path=str(items_path),
            output_dir=str(per_source_out),
            model=key,
            batch_size=batch_size,
            device=device,
            table_text_mode=table_text_mode,
            remote_endpoint=remote_endpoint,
            remote_api_key=remote_api_key,
        )
        sources.append(
            {
                "source_id": source_dir.name,
                "num_items": len(purged),
                "num_embeddings": int(embeddings.shape[0]) if embeddings.size else 0,
                "items_path": str(items_path),
                "embeddings_path": str(per_source_out / "embeddings.npy"),
                "item_ids_path": str(per_source_out / "item_ids.json"),
            }
        )
    return sources


# ---------------------------------------------------------------------------
# Merge per-source artefacts and build the per-model index
# ---------------------------------------------------------------------------


def merge_and_index(
    *,
    key: str,
    spec: EmbeddingModelSpec,
    stage5_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    all_items: list[dict[str, Any]] = []
    all_emb: list[np.ndarray] = []
    all_ids: list[str] = []
    for source_dir in sorted(d for d in stage5_root.iterdir() if d.is_dir()):
        items_path = source_dir / "items.jsonl"
        emb_path = source_dir / "embeddings.npy"
        ids_path = source_dir / "item_ids.json"
        if not (items_path.exists() and emb_path.exists() and ids_path.exists()):
            continue
        all_items.extend(_read_jsonl(items_path))
        all_emb.append(np.load(str(emb_path)).astype(np.float32))
        all_ids.extend(str(i) for i in json.loads(ids_path.read_text(encoding="utf-8")))

    if not all_items:
        raise ValueError(f"[{key}] no per-source stage5 artefacts to merge.")

    merged_dir = output_root / "_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_items = merged_dir / "items.jsonl"
    merged_emb = merged_dir / "embeddings.npy"
    merged_ids = merged_dir / "item_ids.json"
    _write_jsonl(merged_items, all_items)
    np.save(str(merged_emb), np.vstack(all_emb).astype(np.float32))
    merged_ids.write_text(json.dumps(all_ids), encoding="utf-8")

    index_dir = output_root / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    collection_name = f"surgagent_kb_v2__{_sanitize_key(key)}"
    print(f"  [{key}] indexing into collection {collection_name!r} at {index_dir}")
    manifest = build_index(
        items_path=merged_items,
        embeddings_path=merged_emb,
        item_ids_path=merged_ids,
        index_path=index_dir,
        collection_name=collection_name,
        force=True,
    )
    return {
        "collection_name": collection_name,
        "index_path": str(index_dir),
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def run_harness_for_key(
    *,
    key: str,
    index_path: Path,
    collection_name: str,
    probe_queries: Path,
    hard_negatives: Path | None,
    eval_dir: Path,
    top_k: int,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> dict[str, Any]:
    from surgagent.knowledge_base.eval.harness import run_harness
    from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase

    kb_cfg: dict[str, Any] = {
        "collection_name": collection_name,
        "index_path": str(index_path),
        "embed_model_key": key,
    }
    if remote_endpoint:
        kb_cfg["remote_endpoint"] = remote_endpoint
    if remote_api_key:
        kb_cfg["remote_api_key"] = remote_api_key
    kb = QdrantKnowledgeBase(config=kb_cfg)
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary = run_harness(
        probe_queries_path=probe_queries,
        output_dir=eval_dir,
        top_k=top_k,
        kb=kb,
        hard_negatives_path=hard_negatives,
    )
    return summary


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _probe_query_provenance(summary: dict[str, Any]) -> dict[str, Any] | None:
    """Read the probe-queries JSONL referenced by a summary and extract the
    generator model + provider from its first record."""
    path = summary.get("probe_queries_path")
    if not path:
        return None
    pq_file = Path(path)
    if not pq_file.exists():
        return None
    try:
        with pq_file.open("r", encoding="utf-8") as fh:
            first = fh.readline().strip()
        if not first:
            return None
        rec = json.loads(first)
    except (OSError, json.JSONDecodeError):
        return None
    return {
        "path": str(pq_file),
        "llm_model": rec.get("llm_model"),
        "llm_provider": rec.get("llm_provider"),
    }


def build_comparison_table(model_keys: list[str]) -> tuple[str, list[dict[str, Any]]]:
    """Collect per-model summary.json files into a Markdown table + JSON."""
    rows: list[dict[str, Any]] = []
    provenance: dict[str, Any] | None = None
    for key in model_keys:
        summary_path = _model_dir(key) / "eval" / "summary.json"
        if not summary_path.exists():
            rows.append({"model": key, "status": "missing summary.json"})
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        overall = summary.get("overall") or {}
        embed_meta = summary.get("embed_meta") or {}
        if provenance is None:
            provenance = _probe_query_provenance(summary)
        rows.append(
            {
                "model": key,
                "n_queries": overall.get("n_queries"),
                "recall@1": overall.get("recall@1"),
                "recall@5": overall.get("recall@5"),
                "recall@10": overall.get("recall@10"),
                "mrr": overall.get("mrr"),
                "ndcg@10": overall.get("ndcg@10"),
                "elapsed_sec": summary.get("elapsed_sec"),
                "dim": embed_meta.get("dim"),
                "collection": embed_meta.get("collection_name"),
            }
        )

    headers = [
        "model",
        "n_queries",
        "recall@1",
        "recall@5",
        "recall@10",
        "mrr",
        "ndcg@10",
        "elapsed_sec",
        "dim",
    ]
    preamble: list[str] = []
    if provenance:
        llm = provenance.get("llm_model") or "unknown"
        provider = provenance.get("llm_provider") or "unknown"
        preamble.extend(
            [
                "**Evaluation setup.** Probe queries and gold chunk IDs were generated"
                f" once with `{llm}` ({provider}) under issue #89 Phase 1 and are held"
                " fixed across all ablation rows so the comparison is fair. "
                "`recall@K`, `MRR`, `NDCG@10` are pure ranking metrics — no model is"
                " involved in their computation; the only thing that changes per row"
                " is the retriever (that row's model as query encoder + that row's"
                " Qdrant collection).",
                "",
                f"Probe queries: `{provenance.get('path')}`",
                "",
            ]
        )
    lines = list(preamble) + [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(h)) for h in headers) + " |")
    return "\n".join(lines) + "\n", rows


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_sweep(
    *,
    model_keys: list[str],
    probe_queries: Path | None,
    hard_negatives: Path | None,
    top_k: int,
    batch_size: int,
    device: str | None,
    table_text_mode: str,
    skip_embedding: bool,
    skip_harness: bool,
    remote_endpoint: str | None = None,
    remote_api_key: str | None = None,
) -> dict[str, Any]:
    registry = load_registry()
    missing = [k for k in model_keys if k not in registry]
    if missing:
        raise SystemExit(
            f"Unknown registry keys: {missing}. Available: {sorted(registry)}"
        )

    stage4_root = kb_v2_stage_dir("stage4")
    ablation_root_path = ablation_root()
    ablation_root_path.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for key in model_keys:
        spec = registry[key]
        model_dir = _model_dir(key)
        stage5_root = model_dir / "stage5"
        output_root = model_dir / "output"
        eval_dir = model_dir / "eval"

        t0 = time.time()
        print(f"\n===== {key} ({spec.backend}, dim={spec.dim}) =====")

        if not skip_embedding:
            stage5_root.mkdir(parents=True, exist_ok=True)
            run_per_model_embedding(
                key=key,
                spec=spec,
                stage4_root=stage4_root,
                out_root=stage5_root,
                batch_size=batch_size,
                device=device,
                table_text_mode=table_text_mode,
                remote_endpoint=remote_endpoint,
                remote_api_key=remote_api_key,
            )
            index_info = merge_and_index(
                key=key,
                spec=spec,
                stage5_root=stage5_root,
                output_root=output_root,
            )
        else:
            # Pick up an earlier run.
            index_dir = output_root / "index"
            collection_name = f"surgagent_kb_v2__{_sanitize_key(key)}"
            if not index_dir.exists():
                raise FileNotFoundError(
                    f"[{key}] --skip-embedding set but no index at {index_dir}"
                )
            index_info = {
                "collection_name": collection_name,
                "index_path": str(index_dir),
                "manifest": None,
            }

        if skip_harness or probe_queries is None:
            results.append(
                {
                    "model": key,
                    "index": index_info,
                    "harness": "skipped",
                    "elapsed_sec": round(time.time() - t0, 1),
                }
            )
            continue

        summary = run_harness_for_key(
            key=key,
            index_path=Path(index_info["index_path"]),
            collection_name=index_info["collection_name"],
            probe_queries=probe_queries,
            hard_negatives=hard_negatives,
            eval_dir=eval_dir,
            top_k=top_k,
            remote_endpoint=remote_endpoint,
            remote_api_key=remote_api_key,
        )
        results.append(
            {
                "model": key,
                "index": index_info,
                "harness_summary_path": str(eval_dir / "summary.json"),
                "overall": summary.get("overall"),
                "elapsed_sec": round(time.time() - t0, 1),
            }
        )

    table_md, rows = build_comparison_table(model_keys)
    (ablation_root_path / "ablation_summary.md").write_text(table_md, encoding="utf-8")
    (ablation_root_path / "ablation_summary.json").write_text(
        json.dumps({"rows": rows, "runs": results}, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {ablation_root_path / 'ablation_summary.md'}")
    return {"rows": rows, "runs": results}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_probe_queries() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "surgagent"
        / "knowledge_base"
        / "data"
        / "derived"
        / "eval"
        / "probe_queries.jsonl"
    )


def _default_hard_negatives() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "surgagent"
        / "knowledge_base"
        / "data"
        / "derived"
        / "eval"
        / "hard_negatives.jsonl"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--models",
        nargs="+",
        required=False,
        help="Registry keys to run; defaults to all keys in the registry.",
    )
    parser.add_argument(
        "--probe-queries",
        type=Path,
        default=_default_probe_queries(),
        help="probe_queries.jsonl produced by #89 Phase 1.",
    )
    parser.add_argument(
        "--hard-negatives",
        type=Path,
        default=_default_hard_negatives(),
        help="Optional hard_negatives.jsonl sidecar.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device",
        default=None,
        help="Explicit device override (cuda | mps | cpu).",
    )
    parser.add_argument(
        "--table-text-mode",
        default="caption-first",
        choices=("legacy", "caption-first"),
    )
    parser.add_argument(
        "--skip-embedding",
        action="store_true",
        help="Reuse existing per-model stage5 + index (only re-run harness).",
    )
    parser.add_argument(
        "--skip-harness",
        action="store_true",
        help="Build embeddings + index only; do not run the harness.",
    )
    parser.add_argument(
        "--only-table",
        action="store_true",
        help=(
            "Skip everything and just regenerate ablation_summary.{md,json} "
            "from existing per-model summary.json files."
        ),
    )
    parser.add_argument(
        "--remote-endpoint",
        default=None,
        help=(
            "If set, both doc-side embedding and query-side harness calls go "
            "through this hosted embed server (see scripts/embed_server.py). "
            "The server must have the same registry YAML available."
        ),
    )
    parser.add_argument(
        "--remote-api-key-env",
        default=None,
        help="Env var holding the Bearer token for --remote-endpoint.",
    )
    args = parser.parse_args(argv)

    import os as _os

    remote_api_key = (
        _os.environ.get(args.remote_api_key_env)
        if args.remote_api_key_env
        else None
    )

    registry = load_registry()
    model_keys = args.models or list(registry.keys())

    if args.only_table:
        table_md, rows = build_comparison_table(model_keys)
        (ablation_root() / "ablation_summary.md").write_text(table_md, encoding="utf-8")
        (ablation_root() / "ablation_summary.json").write_text(
            json.dumps({"rows": rows}, indent=2), encoding="utf-8"
        )
        print(table_md)
        return 0

    probe_queries: Path | None = args.probe_queries
    if args.skip_harness:
        probe_queries = None
    elif not probe_queries.exists():
        parser.error(f"probe queries not found: {probe_queries}")

    hard_negatives: Path | None = args.hard_negatives
    if hard_negatives and not hard_negatives.exists():
        hard_negatives = None

    run_sweep(
        model_keys=model_keys,
        probe_queries=probe_queries,
        hard_negatives=hard_negatives,
        top_k=args.top_k,
        batch_size=args.batch_size,
        device=args.device,
        table_text_mode=args.table_text_mode,
        skip_embedding=args.skip_embedding,
        skip_harness=args.skip_harness,
        remote_endpoint=args.remote_endpoint,
        remote_api_key=remote_api_key,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
