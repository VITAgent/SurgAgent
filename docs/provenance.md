# Provenance of this release

The repository started as a clean import (no history) of the authors' research repository.
This page says where each part comes from; `source_provenance.json` lists every file with its
origin and the SHA-256 of the source version.

## Sources

| Origin | What | Source |
|---|---|---|
| Paper commit | Runtime (`surgagent/`, `envs/`, `benchmarks/`), configs, task templates, dataset builders, run/eval/table scripts, SurgWiki pipeline, tests | `gengyuanmax/SurgAgentGym@75bfd22` (9 May 2026): the code the paper's Stage II runs and metric files were produced with |
| Paper run data directory | Label spaces under `data/<dataset>/labels/` that were not tracked in git | the data directory the paper runs read |
| Later commit | `scripts/stats/` and the retrieval-quality scripts used for the camera-ready version | `gengyuanmax/SurgAgentGym@04dc157` |
| Bootstrap import | `tools/`, data catalog and checksum manifests, CI, packaging fixes | this repository's first commit |
| Added for release | Reproduction scripts, hard-set id list and materializer, documentation, license, tests for the new tools | — |

## How the paper commit was identified

The paper's raw results store every model request. Matching the logged system prompt and tool
descriptions against the repository history narrowed the C2/C2R harness to the `tool-calling`
branch between 2 and 9 May 2026. The runtime did not change between the metric computation
(6–7 May) and 9 May. Re-running this code reproduces the logged requests and the metric files
(`known_issues.md`, item 9).

## Changes relative to the paper commit

Behaviour of the paper settings is unchanged. The changes are:

- **Scope.** Configs, CLI choices and environment validation are limited to what the paper
  evaluates: the 17 agent configs; conditions C0/C1/C2/C2R; visual configs V0/V1; the
  dataset–task pairs of SurgKnowBench. Removed: unreported model configs, the unused C3/C4/C-Full
  and V2/V3 placeholders, the Endoscapes builder, cluster job scripts, one-off migration
  scripts, and stale or internal design notes.
- **Dataset builders.**
  - HeiChole uses the paper's 12/12 video split; the old 80/20 rule did not produce the
    paper's test set.
  - CholecT50 tool localization merges list-shaped answers and finds the challenge-val frames
    in `cholect50/videos/`; the old code wrote empty answers or no file at all.
  - Builders never overwrite the tracked templates and label spaces.
  - PitVis has the opt-in `--align-frames-to-seconds`.
- **Data.** Templates and label spaces are tracked. SurgKnowBench-Hard is released as an id
  list. Checksum manifests use the paths of a local build.
- **Portability.** Machine-specific paths, host names and user names are removed (the SurgWiki
  source root is now `SURGAGENT_KB_SOURCE_DATA`). The `kb` extra declares `peft` and
  `kb-ingest` declares `lxml`. Packaging fixes from the bootstrap import (scripts and configs
  in the wheel, lazy ingest imports) are carried over.
- **Tests.** Stale expectations and data-dependent tests are skipped with stated reasons
  (`tests/conftest.py`). Tests that need optional extras skip when those extras are absent.
- **License.** CC BY-NC 4.0 as stated in the paper (App. G); the inherited package metadata
  said MIT.
