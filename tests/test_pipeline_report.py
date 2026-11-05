"""Unit tests for the pipeline visualization (#82).

Covers the passive manifest reader, the per-stage summarizer, and the Mermaid
+ Markdown renderers. The rich CLI output is not exercised directly (rendering
goes to a TTY), but the underlying data flow it reads is.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import pytest

from surgagent.knowledge_base.ingest import pipeline_report as pr


def _write_manifest(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def kb_root(tmp_path, monkeypatch):
    """Build a fake KB_V2_ROOT with all six stage manifests."""
    root = tmp_path / "kb_v2"
    stages = {
        "stage1": root / "stage1_classified" / "manifest.json",
        "stage2": root / "stage2_layout" / "manifest.json",
        "stage3": root / "stage3_elements" / "manifest.json",
        "stage4": root / "stage4_chunks" / "manifest.json",
        "stage5": root / "stage5_embeddings" / "manifest.json",
        "output": root / "output" / "index" / "manifest.json",
    }
    _write_manifest(stages["stage1"], {
        "created_at": "2026-04-08T00:00:00+00:00",
        "num_sources": 1420,
        "num_ready": 1417,
        "num_skipped": 3,
        "by_family": {"guideline": 79, "statpearls": 1337},
        "by_route": {"mineru_parsed": 1416, "case_library": 4},
    })
    _write_manifest(stages["stage2"], {
        "created_at": "2026-04-09T00:00:00+00:00",
        "processed": 5,
        "skipped": 0,
        "html_fallbacks": 0,
        "failures": [],
    })
    _write_manifest(stages["stage3"], {
        "created_at": "2026-04-09T01:00:00+00:00",
        "processed": 1417,
        "entries": [{"entry_id": f"e{i}"} for i in range(3)],
    })
    _write_manifest(stages["stage4"], {
        "created_at": "2026-04-13T00:00:00+00:00",
        "source_chunk_counts": {"statpearls": 20204, "sages_guidelines": 2702, "wses_guidelines": 1030},
        "chunking_config": {"max_tokens": 512, "min_tokens": 100},
    })
    _write_manifest(stages["stage5"], {
        "created_at": "2026-04-13T12:00:00+00:00",
        "embed_model": "medcpt",
        "table_text_mode": "caption-first",
        "processed_sources": [
            {"source_id": "statpearls", "num_items": 18734, "num_embeddings": 18734},
            {"source_id": "wses_guidelines", "num_items": 960, "num_embeddings": 960},
        ],
    })
    _write_manifest(stages["output"], {
        "created_at": "2026-04-15T00:00:00+00:00",
        "num_records": 22002,
        "num_excluded": 469,
        "num_missing_embeddings": 0,
        "embedding_dim": 768,
        "collection_name": "surgagent_kb_v2",
        "num_table_image_embeddings": 0,
    })

    # Repoint every stage lookup at our fake root.
    from surgagent.knowledge_base.ingest import _paths

    stage_dirs = {
        "stage1": root / "stage1_classified",
        "stage2": root / "stage2_layout",
        "stage3": root / "stage3_elements",
        "stage4": root / "stage4_chunks",
        "stage5": root / "stage5_embeddings",
        "output": root / "output" / "index",
    }
    monkeypatch.setattr(_paths, "KB_V2_STAGE_DIRS", stage_dirs)
    monkeypatch.setattr(_paths, "KB_V2_ROOT", root)
    monkeypatch.setattr(pr, "KB_V2_ROOT", root)
    return root


class TestLoadSnapshot:
    def test_reads_all_six_stages(self, kb_root):
        snap = pr.load_snapshot()
        names = [s.name for s in snap.stages]
        assert names == ["stage1", "stage2", "stage3", "stage4", "stage5", "output"]
        assert all(s.present for s in snap.stages)

    def test_missing_manifest_marked_absent(self, kb_root):
        # Delete stage5 manifest; snapshot must not raise.
        (kb_root / "stage5_embeddings" / "manifest.json").unlink()
        snap = pr.load_snapshot()
        stage5 = snap.by_name("stage5")
        assert stage5 is not None
        assert stage5.present is False
        assert stage5.metrics == {}

    def test_by_name_returns_none_on_miss(self, kb_root):
        snap = pr.load_snapshot()
        assert snap.by_name("does-not-exist") is None

    def test_stage1_metrics(self, kb_root):
        snap = pr.load_snapshot()
        m = snap.by_name("stage1").metrics
        assert m["sources_total"] == 1420
        assert m["sources_ready"] == 1417
        assert m["families"] == {"guideline": 79, "statpearls": 1337}

    def test_stage4_aggregates_chunk_count(self, kb_root):
        snap = pr.load_snapshot()
        m = snap.by_name("stage4").metrics
        assert m["chunks_total"] == 20204 + 2702 + 1030
        assert m["per_source"]["statpearls"] == 20204

    def test_stage5_aggregates_embedding_count(self, kb_root):
        snap = pr.load_snapshot()
        m = snap.by_name("stage5").metrics
        assert m["items_total"] == 18734 + 960
        assert m["embeddings_total"] == 18734 + 960
        assert m["per_source"]["statpearls"] == 18734

    def test_tolerates_malformed_json(self, tmp_path, kb_root):
        # Malformed JSON must not kill the whole reader.
        (kb_root / "stage2_layout" / "manifest.json").write_text("{not json", encoding="utf-8")
        snap = pr.load_snapshot()
        stage2 = snap.by_name("stage2")
        assert stage2.present is False


class TestRenderMermaid:
    def test_all_headlines_appear(self, kb_root):
        snap = pr.load_snapshot()
        out = pr.render_mermaid(snap)
        assert out.startswith("flowchart LR")
        assert "1417 sources ready" in out
        assert "23,936 chunks" in out  # 20204+2702+1030
        assert "19,694 vectors" in out  # 18734+960
        assert "22,002 records in Qdrant" in out

    def test_arrows_connect_all_stages(self, kb_root):
        snap = pr.load_snapshot()
        out = pr.render_mermaid(snap)
        assert "S1 --> S2" in out
        assert "S2 --> S3" in out
        assert "S5 --> OUT" in out

    def test_missing_stage_marked(self, kb_root):
        (kb_root / "stage5_embeddings" / "manifest.json").unlink()
        snap = pr.load_snapshot()
        out = pr.render_mermaid(snap)
        # Stage 5 node exists but carries a "missing" marker.
        assert "(missing)" in out


class TestRenderMarkdown:
    def test_contains_mermaid_block(self, kb_root):
        snap = pr.load_snapshot()
        md = pr.render_markdown(snap, now=_dt.datetime(2026, 4, 15, 10, 0, tzinfo=_dt.timezone.utc))
        assert "```mermaid" in md
        assert "```\n" in md
        assert "flowchart LR" in md

    def test_header_includes_timestamp(self, kb_root):
        snap = pr.load_snapshot()
        md = pr.render_markdown(snap, now=_dt.datetime(2026, 4, 15, 10, 0, tzinfo=_dt.timezone.utc))
        assert md.startswith("# KB Ingest Pipeline — 2026-04-15 10:00 UTC")

    def test_per_source_chunk_table_sorted_desc(self, kb_root):
        snap = pr.load_snapshot()
        md = pr.render_markdown(snap)
        idx_sp = md.index("statpearls")
        idx_sg = md.index("sages_guidelines")
        idx_wses = md.index("wses_guidelines")
        assert idx_sp < idx_sg < idx_wses  # largest-first ordering

    def test_missing_stage_row_still_rendered(self, kb_root):
        (kb_root / "stage5_embeddings" / "manifest.json").unlink()
        snap = pr.load_snapshot()
        md = pr.render_markdown(snap)
        assert "Stage 5 — Embeddings" in md
        # Absence glyph in the "Present" column.
        assert "| Stage 5 — Embeddings | · |" in md

    def test_missing_stage_has_no_per_source_table(self, kb_root):
        (kb_root / "stage5_embeddings" / "manifest.json").unlink()
        snap = pr.load_snapshot()
        md = pr.render_markdown(snap)
        assert "### Embeddings per source" not in md


class TestFormatCell:
    def test_ints_get_thousands_separator(self):
        assert pr._format_cell(1234567) == "1,234,567"

    def test_none_becomes_em_dash(self):
        assert pr._format_cell(None) == "—"

    def test_empty_dict_becomes_em_dash(self):
        assert pr._format_cell({}) == "—"

    def test_dict_items_joined(self):
        assert pr._format_cell({"a": 1, "b": 2}) == "a: 1, b: 2"

    def test_bool_is_human_readable(self):
        assert pr._format_cell(True) == "yes"
        assert pr._format_cell(False) == "no"


class TestMainSmoke:
    def test_writes_report_to_custom_path(self, tmp_path, kb_root, capsys):
        out = tmp_path / "ingest.md"
        rc = pr.main(["--report", str(out), "--no-cli"])
        assert rc == 0
        assert out.exists()
        content = out.read_text()
        assert "flowchart LR" in content
        assert "Stage 1 — Classify" in content


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
