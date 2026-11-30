# SurgWiki knowledge base

SurgWiki is the surgical knowledge base behind the agent's `retrieve()` tool. It indexes four source types, which are also the values of `retrieve(source_type=...)`:

| `source_type` | Content | Built by |
| --- | --- | --- |
| `guideline` | SAGES, WSES and Tokyo Guidelines 2018 | staged text pipeline (`scripts/rebuild_kb.py`) |
| `textbook` | StatPearls, Open Manual of Surgery, reference textbooks | staged text pipeline (`scripts/rebuild_kb.py`) |
| `tutorial_video` | SurgLaVi narrated clips (caption text + 1 FPS frames) | `scripts/knowledge_base/*surglavi*` + `scripts/ingest_legacy_kb.py` |
| `case_record` | label-runs from the training splits of the benchmark datasets | `scripts/knowledge_base/build_dataset_chunks.py` + `scripts/ingest_legacy_kb.py` |

The repository ships the pipeline only, not the source data or the built index. Obtain every source from its provider under its own license.

## Paths

All defaults are relative to the repository root (see `surgagent/knowledge_base/ingest/_paths.py`):

| Location | Default | Contents |
| --- | --- | --- |
| collected sources | `kb_source_collection/kb_pipeline/sources/` | `<source_id>/<entry_id>/content.pdf` + `article_record.json` for `sages_guidelines`, `tg18_guidelines`, `wses_guidelines`, `books` |
| source data | `surgagent/knowledge_base/data/source_data/` (override: `SURGAGENT_KB_SOURCE_DATA`) | staged downloads (`_statpearls_source/`, `_open_manual_surgery_source/`) and MinerU outputs (`<source_id>_hybrid/<entry_id>/parsed_elements.json`) |
| derived artifacts | `surgagent/knowledge_base/data/derived/kb_v2/` | stage outputs, merged items, Qdrant storage, BM25 sidecar |
| tutorial / case chunks | `raw_data/knowledge_base/chunks/{tutorial_video,case_record}/` | chunk JSONL files consumed by `ingest_legacy_kb.py` |

`surgagent/knowledge_base/data/` and `raw_data/` are git-ignored.

## Building the index

Run the commands from the repository root.

### 1. Text sources (guidelines and textbooks)

Parse the PDFs with MinerU. Start the server on a GPU machine and point the client at it:

```bash
python scripts/start_mineru_server.py            # on the GPU machine
export MINERU_SERVER_URL=http://localhost:8888   # forward the port if remote
python scripts/fetch_open_manual_surgery.py      # optional: Open Manual of Surgery
python scripts/parse_all_guidelines.py --output-suffix _hybrid
```

Without `MINERU_SERVER_URL`, `parse_pdf` falls back to a local Docling parse (`pip install -e '.[kb-ingest]'`).

Then run the staged pipeline:

```bash
python scripts/rebuild_kb.py
```

| Stage | Function | Output (under `derived/kb_v2/`) |
| --- | --- | --- |
| 1 Classification | `run_stage1_classification` | `stage1_classified/classified_sources.jsonl` |
| 2 Layout | `run_stage2_layout` | `stage2_layout/<source_id>/<entry_id>/typed_elements.jsonl` |
| 3 Tables / figures | `run_stage3_visual_handling` | `stage3_elements/<source_id>/<entry_id>/handled_elements.jsonl` (captions, in-text mentions) |
| 4 Chunking | `run_stage4_chunking` | `stage4_chunks/<source_id>/chunks.jsonl` (heading-aware, ~512 words, breadcrumb) |
| 5 Filtering + embedding | `run_stage5_metadata_embedding` | `stage5_embeddings/<source_id>/{items.jsonl,embeddings.npy,item_ids.json}` (+ image sidecars) |
| Output | `build_stage_output_index` | `output/_merged/`, `output/index/{qdrant/,bm25_tokens.json,manifest.json}` |

Text is embedded with `jina-embeddings-v4` (2048-d); table and figure crops also get an image vector in the same space (`--table-image-model jina-v4`, the default). `--from-stage`/`--to-stage` rerun a span; `--resume` reuses existing artifacts.

### 2. Tutorial videos (SurgLaVi)

```bash
python scripts/knowledge_base/collect_surglavi.py        # download filtered videos (yt-dlp)
python scripts/knowledge_base/build_surglavi_chunks.py   # caption-aligned chunks
python scripts/knowledge_base/extract_tutorial_frames.py \
    --input  raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl \
    --output raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl
python scripts/knowledge_base/validate_canonical_chunks.py
```

### 3. Case records

```bash
python scripts/knowledge_base/build_dataset_chunks.py          # label-runs from data/<dataset>/train/*.jsonl
python scripts/knowledge_base/select_case_representatives.py   # one chunk per (procedure, dataset, task, label set)
```

The second step writes `raw_data/knowledge_base/chunks/case_record_curated/`, which `ingest_legacy_kb.py` reads.

### 4. Add tutorial and case chunks to the index

```bash
python scripts/ingest_legacy_kb.py
```

This embeds the transcripts and case statements with `jina-embeddings-v4` and appends them to the existing collection. Tutorial-video frames additionally get one image vector per clip: the 4 frames `retrieve()` shows (`--frames-per-clip`) are image-embedded with `jina-embeddings-v4` and mean-pooled. This needs the `image` vector space that step 1 creates. Case-record frames are stored in the payload (`image_paths`) and returned with the hit, but not embedded.

## Retrieval

```python
from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase

kb = QdrantKnowledgeBase(config={"url": "http://localhost:6333"})
results = kb.retrieve("criteria for the critical view of safety", source_type="guideline")
```

`retrieve()` filters by `source_type`, fuses dense (text and image vectors) and BM25 rankings with reciprocal rank fusion, reranks the top 30 with `jina-reranker-v2-base-multilingual`, and returns the best chunk. See [`docs/retrieve_pipeline.md`](../../docs/retrieve_pipeline.md) for the tool contract and per-episode budget. Set `QDRANT_URL` to share one Qdrant server across agent processes, and `SURGAGENT_KB_INDEX_PATH` to the index directory holding `bm25_tokens.json` if it is not at the default location. A populated collection without its BM25 sidecar is rejected, because retrieval is always hybrid.

SurgWiki-Open is SurgWiki without the commercial reference textbooks (`source_id` `books`). Build the index without them, or run condition `C2-Open`, which excludes them at query time. The other retrieval ablations are conditions as well (`C2-Budget1`, `C2-Budget3`, `C2-NoCase`, see [`docs/retrieve_pipeline.md`](../../docs/retrieve_pipeline.md) §8).

`search()` returns a top-K weighted hybrid and backs the embedding-model evaluation (`scripts/run_embedding_ablation.py`, `surgagent/knowledge_base/eval/`).
