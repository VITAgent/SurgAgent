# Scripts

Run everything from the repository root. [`../docs/reproduce.md`](../docs/reproduce.md) shows
the order.

## Reproduction entry points (`reproduce/`)

| Script | Purpose |
|---|---|
| `reproduce/serve_vllm.sh <model> [port]` | Serve an open-weight backbone with the paper's vLLM flags |
| `reproduce/run_stage1.sh <model> [base_url]` | Stage I: no tools, full test split, all dataset–task pairs |
| `reproduce/run_stage2.sh <model> <C1\|C2\|C2R> [base_url]` | Stage II: SurgAgentGym on SurgKnowBench-Hard |
| `reproduce/evaluate.sh stage1\|stage2 [conds]` | Score results into `eval_results*/v0/<cond>/` |

## Benchmark construction

| Script | Purpose |
|---|---|
| `preprocess/extract_*_frames.py`, `preprocess/extract_autolaparo_task3.py` | Frame extraction from the original videos / archives |
| `preprocess/preprocess_*.py` | Original annotations → `data/<dataset>/{train,test}/<task>.jsonl` |
| `build_hard_from_ids.py` | Materialize SurgKnowBench-Hard from `data/splits/surgknowbench_hard_ids.jsonl` |
| `build_downsample_jsonl.py`, `build_stage1_hard_subset.py`, `build_final_hard_subset.py` | How the hard set was selected from Stage I panel scores. They document the method; the selected ids are released. |
| `build_tasks.py` | Generic task builder used by `benchmarks.task_builder` |

## Running and scoring

| Script | Purpose |
|---|---|
| `run_batch.py` (`surgagent-batch`) | Run one agent over one dataset/task split; resumable |
| `run_openai_batch.py`, `run_openai_batch_loop.py`, `run_claude_batch_loop.py` | Batch-API runners for the proprietary models |
| `recover_openai_batch_loop_outputs.py`, `prune_incomplete_result_records.py`, `backfill_result_ground_truth.py` | Repair result files from interrupted batch runs |
| `eval_batch.py` | Score an episodic results file |
| `recompute_no_tool_class.py` | Re-pool label-set metrics from saved outputs |
| `run_chatbot.py` (`surgagent-chatbot`) | Interactive single-episode runner for debugging |

## Tables and statistics

| Script | Purpose |
|---|---|
| `build_c0_breakdown_tables.py`, `build_c0_full_suite_summary.py`, `build_c0_full_suite_colored.py`, `build_c0_baselines.py` | Stage I tables and Random / Majority baselines |
| `build_c2_hard_breakdown_tables.py`, `build_c0c2_hard_tables.py`, `build_c0_c1_hard_tables.py` | Stage II tables |
| `stats/` | Video-clustered bootstrap, rank distributions, BH-FDR tests, paired tool effect |
| `build_retrieval_annotation.py`, `llm_judge_backend.py`, `analyze_backend_annotations.py` | Retrieval-quality study: expert annotation sheet, GPT-5 judge, agreement / AUROC / Precision@1 |

## SurgWiki construction

| Script | Purpose |
|---|---|
| `fetch_open_manual_surgery.py`, `parse_all_guidelines.py`, `start_mineru_server.py` | Fetch PDF/HTML sources and parse them with MinerU |
| `rebuild_kb.py` | Staged ingest of the text sources: classify → layout → visual handling → chunk → embed/index |
| `knowledge_base/` | Tutorial-video (SurgLaVi) and case-record chunks, case-record selection, validation |
| `ingest_legacy_kb.py` | Embed tutorial-video and case-record chunks and add them to the index |
| `embed_server.py`, `backfill_table_images.py` | Remote embedding server and table-image enrichment |

Source documents are not redistributed; see
[`../surgagent/knowledge_base/README.md`](../surgagent/knowledge_base/README.md).
