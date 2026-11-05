"""Probe-query generation for the retrieval evaluation set (#89, Phase 1).

For each KB chunk, generate three natural-language queries (easy / medium /
hard) that a surgical agent might issue via ``retrieve()``.  Queries must
reflect knowledge-need articulations per the #88 interface contract -- not
raw observations, not keyword soup.

Usage
-----
::

    python -m surgagent.knowledge_base.eval.probe_queries \\
        --config configs/eval/probe_queries.yaml \\
        --source sages_guidelines \\
        --limit 50

Output
------
JSONL at ``config.output_path``, one record per generated query::

    {"query_id": "q_sages_guidelines__...__ch0042__easy",
     "chunk_id": "sages_guidelines__...__ch0042",
     "query": "...",
     "difficulty": "easy",
     "knowledge_type": null,
     "source_type": "guideline",
     "modality": "text",
     "hard_negative_ids": []}

Hard negatives are intentionally left empty here -- they are produced in a
separate pass (Phase 1b) so query generation and negative nomination can be
iterated independently.

Resumability
------------
Existing queries in ``output_path`` are scanned on startup; chunks whose
``chunk_id`` already appears are skipped.  Safe to rerun after a crash or
when adding new chunks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml
from dotenv import load_dotenv

import re

load_dotenv()

from surgagent.knowledge_base.ingest._paths import resolve_pipeline_path
from surgagent.knowledge_base.ingest.purge import (
    is_affiliation_like,
    is_low_value_heading,
    is_name_list_like,
    is_reference_like,
)

# Matches "LastName I, LastName I, et al." author rosters that slip past
# is_affiliation_like (which requires a "Department of"-style prefix). The
# first 200 chars of the chunk are enough to characterize a roster.
_AUTHOR_ROSTER_RE = re.compile(
    r"\b[A-Z][a-z]+(?:-[A-Z][a-z]+)?\s+[A-Z]{1,3}\b\s*,\s*"
    r"[A-Z][a-z]+(?:-[A-Z][a-z]+)?\s+[A-Z]{1,3}\b"
)


def _is_author_roster_like(record: dict[str, Any]) -> bool:
    text = str(record.get("text") or "").strip()
    if not text:
        return False
    prefix = " ".join(text[:400].split())
    if "et al" in prefix.lower() and prefix.count(",") >= 3:
        return True
    if _AUTHOR_ROSTER_RE.search(prefix) and prefix.count(",") >= 5:
        return True
    return False

_SOURCE_TYPE_MAP = {
    "sages_guidelines": "guideline",
    "tg18_guidelines": "guideline",
    "wses_guidelines": "guideline",
    "statpearls": "article",
    "cholect50_case_library": "case",
}

_QUERY_SCHEMA: dict[str, Any] = {
    "name": "probe_queries",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "queries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "difficulty": {
                            "type": "string",
                            "enum": ["easy", "medium", "hard"],
                        },
                        "query": {"type": "string"},
                    },
                    "required": ["difficulty", "query"],
                },
            },
        },
        "required": ["queries"],
    },
}

_SYSTEM_PROMPT = """You generate evaluation queries for a surgical knowledge-base \
retrieval system.

Given a KB chunk, produce natural-language queries that a SURGICAL AGENT \
operating mid-procedure might issue via a retrieve() tool when it needs to \
look up knowledge it is missing.

HARD RULES
- Queries MUST be knowledge-need articulations -- describe what the agent \
needs to know, not what it sees.
- Queries MUST NOT be raw scene observations, keyword soup, or \
academic-paper-style questions.
- Each query MUST be answerable primarily by THIS chunk -- not by surface \
keyword overlap with many chunks.
- Use surgical terminology natural to an OR context.
- Do not copy sentences verbatim from the chunk.

DIFFICULTY LEVELS (produce one of each)

- easy: close paraphrase of the chunk's main point; the agent already knows \
what it is asking about.
    chunk topic example : criteria for Critical View of Safety
    easy query example  : What are the criteria for Critical View of Safety \
in laparoscopic cholecystectomy?

- medium: requires semantic understanding; the surface form differs from the \
chunk but the underlying knowledge need is the same. Reframe as the agent's \
intent, not the document's wording.
    chunk topic example : criteria for Critical View of Safety
    medium query example: How do I confirm safe identification of the cystic \
duct before clipping?

- hard: the agent starts from a visual / procedural OBSERVATION and must \
articulate the knowledge gap that observation implies. The query MUST NOT \
restate the observation; it MUST articulate the knowledge-need the \
observation triggers. Pattern: <observation> -> <knowledge need it implies>.
    Example A
      observation         : two tubular structures visible, partial fat \
clearance around the hepatocystic triangle
      hard query          : criteria for confirming Critical View of Safety \
before clipping in laparoscopic cholecystectomy
    Example B
      observation         : gallbladder wall appears severely inflamed and \
densely adherent to surrounding tissue
      hard query          : indications and decision criteria for switching \
from laparoscopic cholecystectomy to a bail-out procedure in difficult \
gallbladder dissection
    Example C
      observation         : adult patient with type II achalasia and prior \
failed pneumatic dilatation
      hard query          : recommended myotomy approach (POEM vs Heller) \
for adult patients with type II achalasia after failed PD

If the chunk does not lend itself to a meaningful observation->need mapping \
(e.g. it is a methodology paragraph or definitional content), produce a hard \
query that still requires multi-hop reasoning to identify the chunk -- not a \
second easy paraphrase.

Return JSON that matches the provided schema exactly. No prose, no markdown."""


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _build_client(config: dict[str, Any]):
    provider = config.get("provider", "openai")
    api_key = config.get("api_key") or os.environ.get("OPENAI_API_KEY")
    base_url = config.get("base_url") or os.environ.get("OPENAI_BASE_URL")

    if provider == "azure":
        import openai

        return openai.AzureOpenAI(
            api_key=api_key or os.environ.get("AZURE_OPENAI_API_KEY"),
            azure_endpoint=base_url or os.environ.get("AZURE_OPENAI_ENDPOINT"),
            api_version=config.get("api_version") or os.environ.get("OPENAI_API_VERSION"),
        )

    if provider == "openai":
        import openai

        return openai.OpenAI(api_key=api_key, base_url=base_url)

    raise ValueError(f"Unsupported provider: {provider!r}")


def _source_type(source_id: str) -> str:
    return _SOURCE_TYPE_MAP.get(source_id, "unknown")


def _load_processed_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    processed: set[str] = set()
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            chunk_id = record.get("chunk_id")
            if chunk_id:
                processed.add(chunk_id)
    return processed


def _iter_chunks(
    chunks_root: Path,
    sources: list[str] | None,
    element_types: set[str],
    min_chunk_chars: int,
) -> Iterator[dict[str, Any]]:
    if sources is None:
        source_dirs = sorted(d for d in chunks_root.iterdir() if d.is_dir())
    else:
        source_dirs = [chunks_root / s for s in sources]

    for source_dir in source_dirs:
        chunks_path = source_dir / "chunks.jsonl"
        if not chunks_path.exists():
            print(f"  [!] Missing chunks file: {chunks_path}", file=sys.stderr)
            continue
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("element_type") not in element_types:
                    continue
                text = record.get("text") or ""
                if len(text) < min_chunk_chars:
                    continue
                # Skip content-poor chunks that produce garbage probe queries:
                # author/affiliation blocks, reference lists, name lists, and
                # low-value heading-only fragments.  These pass the size filter
                # but cannot meaningfully ground a knowledge-need query.
                if is_affiliation_like(record) or is_reference_like(record):
                    continue
                if is_name_list_like(record) or _is_author_roster_like(record):
                    continue
                heading = record.get("section_heading") or (record.get("breadcrumb") or [None])[-1]
                if heading and is_low_value_heading(heading):
                    continue
                yield record


def _build_user_prompt(chunk: dict[str, Any]) -> str:
    breadcrumb = chunk.get("breadcrumb") or chunk.get("section_path") or []
    breadcrumb_str = " > ".join(breadcrumb) if breadcrumb else "(no section)"
    title = chunk.get("title") or "(untitled)"
    source_type = _source_type(str(chunk.get("source_id") or ""))
    text = chunk.get("text") or ""

    return (
        f"DOCUMENT TITLE: {title}\n"
        f"SOURCE TYPE: {source_type}\n"
        f"SECTION: {breadcrumb_str}\n\n"
        f"CHUNK TEXT:\n{text}"
    )


def _call_llm(
    client,
    config: dict[str, Any],
    chunk: dict[str, Any],
) -> list[dict[str, str]]:
    model = config["model"]
    temperature = float(config.get("temperature", 0.4))
    max_tokens = int(config.get("max_tokens", 800))
    n_retries = int(config.get("n_retries", 3))

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(chunk)},
    ]

    last_err: Exception | None = None
    for attempt in range(n_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_schema", "json_schema": _QUERY_SCHEMA},
            )
            content = response.choices[0].message.content or ""
            payload = json.loads(content)
            queries = payload.get("queries") or []
            if not isinstance(queries, list) or not queries:
                raise ValueError("LLM returned no queries")
            return queries
        except Exception as exc:
            last_err = exc
            if attempt < n_retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Query generation failed after {n_retries} attempts: {last_err}")


def _to_output_records(
    chunk: dict[str, Any],
    queries: Iterable[dict[str, str]],
    *,
    llm_model: str,
    llm_provider: str,
) -> list[dict[str, Any]]:
    chunk_id = chunk["item_id"]
    source_id = str(chunk.get("source_id") or "")
    records: list[dict[str, Any]] = []
    for q in queries:
        difficulty = q["difficulty"]
        records.append({
            "query_id": f"q_{chunk_id}__{difficulty}",
            "chunk_id": chunk_id,
            "query": q["query"].strip(),
            "difficulty": difficulty,
            "knowledge_type": chunk.get("knowledge_type"),
            "source_type": _source_type(source_id),
            "source_id": source_id,
            "modality": chunk.get("element_type") or "text",
            "hard_negative_ids": [],
            "llm_model": llm_model,
            "llm_provider": llm_provider,
        })
    return records


def run_generation(
    config: dict[str, Any],
    *,
    sources: list[str] | None,
    limit: int | None,
) -> int:
    chunks_root = resolve_pipeline_path(config["chunks_root"])
    output_path = resolve_pipeline_path(config["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    element_types = set(config.get("element_types") or ["text"])
    min_chunk_chars = int(config.get("min_chunk_chars", 200))

    processed = _load_processed_ids(output_path)
    if processed:
        print(f"Resuming: {len(processed)} chunks already processed.")

    client = _build_client(config)
    llm_model = str(config["model"])
    llm_provider = str(config.get("provider", "openai"))

    generated = 0
    queries_written = 0
    failed = 0

    with output_path.open("a", encoding="utf-8") as fh:
        for chunk in _iter_chunks(chunks_root, sources, element_types, min_chunk_chars):
            if limit is not None and generated >= limit:
                break
            chunk_id = chunk["item_id"]
            if chunk_id in processed:
                continue

            try:
                queries = _call_llm(client, config, chunk)
            except Exception as exc:
                failed += 1
                print(f"  [!] {chunk_id}: {exc}", file=sys.stderr)
                continue

            records = _to_output_records(chunk, queries, llm_model=llm_model, llm_provider=llm_provider)
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                queries_written += 1
            fh.flush()
            processed.add(chunk_id)
            generated += 1

            if generated % 10 == 0:
                print(f"  processed {generated} chunks, {queries_written} queries written")

    print(f"\nDone. {generated} chunks processed, {queries_written} queries written, {failed} failures.")
    print(f"Output: {output_path}")
    return queries_written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval/probe_queries.yaml"),
        help="Path to YAML config (default: configs/eval/probe_queries.yaml).",
    )
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        default=None,
        help="Restrict to a source_id (repeatable). Default: all sources under chunks_root.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of NEW chunks to process this run (use for smoke tests).",
    )
    args = parser.parse_args(argv)

    config_path = args.config
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    if not config_path.exists():
        parser.error(f"Config not found: {config_path}")

    config = _load_config(config_path)
    run_generation(config, sources=args.sources, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
