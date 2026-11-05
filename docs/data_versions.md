# Data versions and publication status

The `camera_ready` archive is organized by provenance, not one uniform release.

| Material | Version boundary | Current use |
| --- | --- | --- |
| `A_paper_submission_2026-05` | Original submission settings | Historical paper inputs/results; initial manifests index its task JSONL files |
| `B_rebuttal_2026-07` | Available rebuttal additions | Incomplete collection; several experiments were run elsewhere |
| `C_after_submission_2026-06_onward` | Revised tasks, KB and debug runs | Separate from the paper inputs/results |

The imported code commit is from after submission. Pinning this code with the historical paper manifest does **not** establish reproduction of the original paper settings.

The source archive's `DATA_PROCESSING_LOG.md` records AutoLaparo channel corrections, PitVis label alignment, cross-dataset KB overlap and changed frame counts/task definitions. Final corrected evaluation status must be established before publishing numerical claims.

The existing trajectory viewer shows newer debug runs. Keep its version/condition labels when it is later linked from the website. It is not bundled in this repository.

Some KB assets are explicitly group-only. Public dataset and KB releases require per-source redistribution review. This private repository contains neither those assets nor original QA records.

The supplied workspace expiry is 2026-11-18 (not revalidated here). The workspace owner should confirm retention and maintain an independent archive; a Git manifest is not a data backup.
