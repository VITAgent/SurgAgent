"""Shared path resolution for the ingest pipeline.

Sources (raw PDFs/HTML) live under ``kb_source_collection/kb_pipeline/sources/``.
Derived outputs (JSONL, embeddings, logs) live under
``surgagent/knowledge_base/data/``. The KB-v2 stage pipeline writes all
artifacts under ``derived/kb_v2`` so every public stage can be inspected
independently.
"""

from __future__ import annotations

import os
from pathlib import Path


def _find_project_root() -> Path:
    """Walk up from this file to find the repo root (contains 'surgagent/')."""
    p = Path(__file__).resolve()
    while p != p.parent:
        if (p / "surgagent").is_dir():
            return p
        p = p.parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()
KB_PIPELINE_ROOT = PROJECT_ROOT / "kb_source_collection" / "kb_pipeline"
SOURCES_ROOT = KB_PIPELINE_ROOT / "sources"

# External SSD with MinerU-parsed data (guidelines + StatPearls).
# Override via the SURGAGENT_SSD_DATA_ROOT env var -- the absolute mount path
# below is the developer-machine default and does not exist in Docker / CI /
# Linux. Stage 1 calls ``SSD_DATA_ROOT.exists()`` before using it, so an
# unset/invalid path transparently falls back to the local source tree.
_DEFAULT_SSD_DATA_ROOT = "/Volumes/Samsung SSD-Bachelorarbeit/Research_data"
SSD_DATA_ROOT = Path(os.environ.get("SURGAGENT_SSD_DATA_ROOT", _DEFAULT_SSD_DATA_ROOT))

# Derived outputs now live alongside the ingest code
DATA_ROOT = PROJECT_ROOT / "surgagent" / "knowledge_base" / "data"
DERIVED_ROOT = DATA_ROOT / "derived"
LOGS_ROOT = DATA_ROOT / "logs"
KB_V2_ROOT = DERIVED_ROOT / "kb_v2"

KB_V2_STAGE_DIRS = {
    "stage1": KB_V2_ROOT / "stage1_classified",
    "stage2": KB_V2_ROOT / "stage2_layout",
    "stage3": KB_V2_ROOT / "stage3_elements",
    "stage4": KB_V2_ROOT / "stage4_chunks",
    "stage5": KB_V2_ROOT / "stage5_embeddings",
    "output": KB_V2_ROOT / "output" / "index",
}


def resolve_pipeline_path(path_str: str) -> Path:
    """Resolve a path relative to the data root.

    Absolute paths are returned as-is.
    Relative paths starting with 'sources/' resolve under KB_PIPELINE_ROOT.
    All other relative paths resolve under DATA_ROOT.
    """
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "sources":
        return KB_PIPELINE_ROOT / path
    return DATA_ROOT / path


def kb_v2_stage_dir(stage_name: str) -> Path:
    """Return the canonical KB-v2 artifact directory for a public stage."""
    try:
        return KB_V2_STAGE_DIRS[stage_name]
    except KeyError as exc:
        valid = ", ".join(sorted(KB_V2_STAGE_DIRS))
        raise ValueError(f"Unknown KB-v2 stage {stage_name!r}. Choose from: {valid}") from exc
