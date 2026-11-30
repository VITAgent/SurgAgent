# Knowledge Base — Ingest Pipeline

The KB ingest pipeline converts raw medical documents (guidelines, StatPearls articles) into chunked, embedded records ready for hybrid retrieval.

## Data Sources

| Source | Count | Format | Location under the parsed-source root |
|--------|-------|--------|-----------------|
| SAGES Guidelines | ~47 | PDF (MinerU-parsed) | `sages_guidelines_hybrid/` |
| TG18 Guidelines | ~11 | PDF (MinerU-parsed) | `tg18_guidelines_hybrid/` |
| WSES Guidelines | ~21 | PDF (MinerU-parsed) | `wses_guidelines_hybrid/` |
| StatPearls | ~1337 | HTML (MinerU-parsed) | `statpearls_hybrid/` |
| Vanderbilt Open Manual of Surgery | ~100 | PDF (MinerU-parsed) | `open_manual_surgery_hybrid/` |
| CholecT50 Case Library | 4 | JSONL | `data/cholect50/` (local) |

All MinerU-parsed sources live under the parsed-source root, set with
`SURGAGENT_SSD_DATA_ROOT` (default `kb_source_collection/kb_pipeline/parsed/`):
```
$SURGAGENT_SSD_DATA_ROOT/
```

Each source directory contains per-document subdirectories with:
- `parsed_elements.json` — MinerU layout output (element types, text, tables, images)
- `article_record.json` — metadata (title, year, procedure, document type)
- `content.pdf` — original PDF

## Pipeline Stages

### Stage 1 — Classification
Discovers sources under the parsed-source root and assigns ingest routes.

```python
from surgagent.knowledge_base.ingest import classify_sources

sources = classify_sources()
# Returns list[ClassifiedSource] with route='mineru_parsed'
```

### Stage 2 — Layout
Loads `parsed_elements.json` into `TypedElement` objects (text, heading, table, figure).

```python
from surgagent.knowledge_base.ingest import run_stage2_layout

run_stage2_layout()
```

### Stage 3 — Visual Handling
Backfills table markdown/HTML, links images to captions, computes QC metrics.

```python
from surgagent.knowledge_base.ingest import run_stage3_visual_handling

run_stage3_visual_handling()
```

### Stage 4 — Chunking
Heading-aware hierarchical chunking with sliding context windows. Default target: ~512 tokens per chunk.

```python
from surgagent.knowledge_base.ingest import run_stage4_chunking

run_stage4_chunking()
```

### Stage 5 — Embedding
Dense embeddings for each chunk via the encoder registry at
`configs/kb/embedding_models.yaml`. Default: **jina-embeddings-v4** (2048d),
selected by the embedding-model ablation. Switch encoders by passing
`--model <registry_key>` to the CLI or editing the config —
11 encoders are available (medcpt 768d, bge-large/base, e5-large-v2,
gte-large, nomic-embed-text-v1.5, all-mpnet-base-v2, jina-v3, jina-v4,
openai-small/large). A BM25 sparse sidecar is built alongside the dense
index regardless of the encoder.

```python
from surgagent.knowledge_base.ingest import run_stage5_metadata_embedding

run_stage5_metadata_embedding()
```

### Output — Index Build
Upserts chunks into the Qdrant collection (named vector `text`, cosine) with a
graph-ready payload, and writes a `bm25_tokens.json` sidecar for local sparse
fusion at retrieval time.

```python
from surgagent.knowledge_base.ingest import build_index

build_index()
```

## Running the Full Pipeline

```bash
python scripts/rebuild_kb.py
```

Or stage by stage:

```python
from surgagent.knowledge_base.ingest import (
    classify_sources,
    run_stage1_classification,
    run_stage2_layout,
    run_stage3_visual_handling,
    run_stage4_chunking,
    run_stage5_metadata_embedding,
    build_index,
)

run_stage1_classification()
run_stage2_layout()
run_stage3_visual_handling()
run_stage4_chunking()
run_stage5_metadata_embedding()
build_index()
```

Each stage reads from the previous stage's output directory and writes to its own. Stages are idempotent — rerunning skips already-processed documents when `resume=True`.

## Retrieval

```python
from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase

kb = QdrantKnowledgeBase()
results = kb.search("cholecystectomy critical view of safety", top_k=5)
for r in results:
    print(f"[{r.relevance_score:.3f}] {r.id}: {(r.content.raw if r.content else r.summary)[:100]}")
```

Hybrid retrieval: dense (Qdrant ANN on the `text` named vector, encoded by
the index's active registry model — jina-v4 2048d by default) fused with
BM25 sparse scores from a local sidecar at α = 0.7, with retrieval priors
down-weighting affiliation/reference/name-list chunks and boosting
recommendation/executive-summary sections.

## Stage Output Layout

All stage outputs are written to `surgagent/knowledge_base/data/derived/kb_v2/`:

```
kb_v2/
  stage1/classified_sources.json      # JSONL, one ClassifiedSource per line
  stage2/{source_id}/{entry_id}/typed_elements.json
  stage3/{source_id}/{entry_id}/handled_elements.json
  stage4/{source_id}/chunks.jsonl
  stage5/{source_id}/chunks.jsonl     # with metadata
  stage5/{source_id}/embeddings.npy   # MedCPT vectors (N x 768)
  stage5/{source_id}/item_ids.json    # chunk IDs matching embedding rows
  output/index/qdrant/                # embedded Qdrant storage (or remote via --qdrant-url)
  output/index/bm25_tokens.json       # BM25 sidecar tokens per chunk
  output/index/manifest.json          # build manifest (num_records, endpoint, ...)
```

## Re-parsing with MinerU

To re-parse all documents with MinerU (e.g. with a different backend):

1. Start the MinerU server on a GPU host: `python scripts/start_mineru_server.py`
2. If the host is remote, forward its port (`ssh -L 8888:localhost:8888 <user>@<gpu-host>`)
3. Run the batch parser:

```bash
export MINERU_SERVER_URL=http://localhost:8888
python scripts/parse_all_guidelines.py --output-suffix _hybrid
```

To fetch and re-parse the Vanderbilt Open Manual of Surgery source as its own
KB category:

```bash
python scripts/fetch_open_manual_surgery.py
export MINERU_SERVER_URL=http://localhost:8888
python scripts/parse_all_guidelines.py --sources open_manual_surgery --output-suffix _hybrid
```

MinerU backends: `pipeline` (CPU), `hybrid-auto-engine` (GPU+CPU), `vlm-auto-engine` (full VLM).
