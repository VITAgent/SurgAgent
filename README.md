# SurgAgent

The VITAgent project repository for the surgical agent environment and benchmark.

**Status:** private infrastructure bootstrap. This is a clean source import with a new Git history, not a public paper release. The current runtime and the archived paper data represent different settings; see [data versions](docs/data_versions.md).

## Repository layout

| Directory | Purpose |
| --- | --- |
| `surgagent/` | Environment interfaces, agent adapters, runners, tools and retrieval |
| `envs/` | SurgAgentGym environment and its tools |
| `benchmarks/` | SurgKnowBench tasks, evaluation and metrics |
| `configs/` | Agent, condition, visual and retrieval configurations |
| `scripts/` | Evaluation, preprocessing and analysis utilities |
| `data/` | Version catalog and checksum manifests; no original frames or QA content |
| `tools/` | Repository validation and data indexing/verification |
| `tests/` | Imported tests and infrastructure regressions |

SurgAgent Evolve remains a separate VITAgent project. The website is maintained in `VITAgent/VITAgent.github.io`.

## Install

Use Python 3.12 for the validated development setup. Other Python versions and optional GPU stacks need their own validation.

```sh
git clone https://github.com/VITAgent/SurgAgent.git
cd SurgAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[openai,toolbox]' pytest
surgagent-batch --help
surgagent-chatbot --help
```

Keep API credentials in environment variables. See `.env.example`. GPU perception, retrieval models and hosted model calls require their respective optional dependencies and resources; the smoke checks do not download models or contact inference APIs.

## Data

Read [data/README.md](data/README.md). Git tracks metadata and SHA-256 checksums. Original data, licensed knowledge-base assets, results and trajectories remain outside this repository. The two initial manifests cover archived **task JSONL files only**, not the image/video frames they reference.

```sh
python tools/validate_repo.py
python tools/data_registry.py list
python tools/data_registry.py verify --root /path/to/camera_ready
```

No complete dataset download is published yet. Do not interpret the catalog as a data redistribution license.

## Source and validation

The import comes from server commit `04dc1577add8841bcc89b60392a49dec6a4674d7`. That commit was not available in the original GitHub remote at the time of import. No old Git history, uncommitted server edits, cluster deployment files, cached KB pickle, raw datasets or experiment outputs were imported. The server originals are unchanged.

See [source provenance](docs/source_provenance.json), [cleanup notes](docs/cleanup.md) and the CI workflow for the exact checks. The inherited package metadata declares MIT; a complete licensing review of the project and third-party assets is still needed before any public release.
