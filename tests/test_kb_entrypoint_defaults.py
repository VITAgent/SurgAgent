"""Running the build scripts without flags reproduces the paper's SurgWiki setup."""

from __future__ import annotations

import pytest

pytest.importorskip("bs4")  # rebuild_kb imports the staged pipeline (kb-ingest extra)

from scripts import ingest_legacy_kb, rebuild_kb  # noqa: E402


def test_rebuild_defaults_match_the_paper_configuration() -> None:
    args = rebuild_kb.build_parser().parse_args([])

    assert args.embed_model == "jina-v4"  # 2048-d text embeddings
    assert args.table_image_model == "jina-v4"  # table/figure crops in the same space
    assert args.target_tokens == 512
    assert "cholect50_case_library" not in rebuild_kb._selected_sources(args)


def test_ingest_defaults_cover_tutorials_and_case_records() -> None:
    args = ingest_legacy_kb.build_parser().parse_args([])

    assert args.source_type == "all"
    assert args.embed_model == "jina-v4"
    assert args.frames_per_clip == 4  # tutorial frames are image-embedded
    assert args.case_subdir == "case_record_curated"
