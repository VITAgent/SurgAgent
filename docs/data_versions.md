# Data versions and publication status

SurgKnowBench was revised after submission. This repository pins the **paper version**: the
code and task definitions that produced the numbers in arXiv:2611.11437.

| Version | Definition | In this repository |
|---|---|---|
| **Paper (May 2026)** | 376,602 test episodes, 952 hard episodes (Tab. 1). Phase is single-frame; CVS and skill are frame intervals (up to 16 frames in Stage I, 4 in Stage II); HeiChole uses a 12/12 video split. | Yes. The builders' defaults, the hard-set ids and the checksums in `data/manifests/` all describe this version. |
| Paper + corrected media | Same ids and labels; PitVis images taken at the labelled second; AutoLaparo phase frames with correct colours | PitVis: `--align-frames-to-seconds`. AutoLaparo: depends on how frames are extracted (`known_issues.md`, items 1–2). Not used for any reported number. |
| Post-submission revisions | Multi-frame phase context, per-frame CVS, revised skill/action episodes, PitVis sampled every second | No |

## Code version

The runtime (`surgagent/`, `envs/`, `benchmarks/`, `configs/`) is the code the paper's Stage II
runs were made with (9 May 2026). Two kinds of evidence back this: logged model requests,
which this code reproduces byte for byte, and the paper's metric files, which it reproduces
exactly (`known_issues.md`, item 9). On top of that runtime, the repository adds:

- the rebuttal-period statistics and retrieval-quality scripts used for the camera-ready
  version;
- fixes to two dataset builders (HeiChole split, CholecT50 tool localization), so that they
  regenerate the paper's files;
- reproduction scripts and the documentation in `docs/`.

## Open items before publishing new numbers

- PitVis phase/tool detection and AutoLaparo phase were measured on misaligned or miscoloured
  images (`known_issues.md`, items 1–2). Publishing corrected numbers means re-running those
  cells.
- Stage I task wording varied across runs (`known_issues.md`, item 3). New Stage I runs with
  this code use one wording for every model.

## Not part of this repository

- **Raw model outputs and metric files** from the paper runs are archived by the authors. They
  are needed to repeat the checks in `known_issues.md`, item 9. A checksum manifest is not a
  backup of that archive.
- **The trajectory viewer** on the project page shows post-submission debug runs, not paper
  runs. Keep its version and condition labels when linking to it.
- **SurgWiki sources and index.** Some knowledge sources are licensed for group use only.
  Releasing the knowledge base needs a per-source redistribution review.
