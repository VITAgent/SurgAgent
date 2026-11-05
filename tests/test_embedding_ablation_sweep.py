"""Unit tests for the embedding-ablation sweep helpers (#83).

These tests exercise the small pure helpers (sanitisation + comparison-table
assembly) and the harness CLI wiring without downloading any models.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_embedding_ablation import (
    _sanitize_key,
    build_comparison_table,
    ablation_root,
)


# ---------------------------------------------------------------------------
# Key sanitisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("medcpt", "medcpt"),
        ("bge-large-en-v1.5", "bge_large_en_v1_5"),
        ("openai-small", "openai_small"),
        ("../bad/key", "bad_key"),
    ],
)
def test_sanitize_key(raw: str, expected: str) -> None:
    assert _sanitize_key(raw) == expected


# ---------------------------------------------------------------------------
# Comparison-table construction (no real runs needed)
# ---------------------------------------------------------------------------


def _write_summary(path: Path, *, recall_at_10: float, dim: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "overall": {
            "n_queries": 1515,
            "recall@1": recall_at_10 * 0.3,
            "recall@5": recall_at_10 * 0.7,
            "recall@10": recall_at_10,
            "mrr": recall_at_10 * 0.5,
            "ndcg@10": recall_at_10 * 0.6,
        },
        "elapsed_sec": 42.0,
        "embed_meta": {"dim": dim, "collection_name": "surgagent_kb_v2__x"},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_comparison_table_from_fake_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "kb_v2" / "ablation"
    fake_root.mkdir(parents=True)

    monkeypatch.setattr(
        "scripts.run_embedding_ablation.ablation_root", lambda: fake_root
    )

    _write_summary(fake_root / "model_a" / "eval" / "summary.json",
                   recall_at_10=0.42, dim=768)
    _write_summary(fake_root / "model_b" / "eval" / "summary.json",
                   recall_at_10=0.81, dim=1024)

    table, rows = build_comparison_table(["model-a", "model-b", "missing-model"])

    assert "| model | n_queries |" in table
    assert "model-a" in table
    assert "model-b" in table

    keys = [r["model"] for r in rows]
    assert keys == ["model-a", "model-b", "missing-model"]

    model_b = next(r for r in rows if r["model"] == "model-b")
    assert model_b["recall@10"] == pytest.approx(0.81, abs=1e-6)
    assert model_b["dim"] == 1024

    missing = next(r for r in rows if r["model"] == "missing-model")
    assert missing.get("status") == "missing summary.json"


def test_ablation_root_under_kb_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    root = ablation_root()
    assert root.name == "ablation"
    assert root.parent.name == "kb_v2"


# ---------------------------------------------------------------------------
# Harness CLI wiring: --embed-model-key builds a KB with embed_model_key set
# ---------------------------------------------------------------------------


def test_harness_cli_accepts_embed_model_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from surgagent.knowledge_base.eval import harness as harness_mod

    probe_path = tmp_path / "probes.jsonl"
    probe_path.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "query": "what is CVS?",
                "chunk_id": "c1",
                "difficulty": "easy",
                "source_type": "guideline",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    captured: dict[str, object] = {}

    class _FakeKB:
        def __init__(self, config: dict[str, object] | None = None) -> None:
            captured["config"] = dict(config or {})

    def _fake_run_harness(**kwargs):  # noqa: ANN003
        captured["kwargs"] = kwargs
        return {"overall": {"recall@1": 0.0}}

    monkeypatch.setattr(harness_mod, "QdrantKnowledgeBase", _FakeKB)
    monkeypatch.setattr(harness_mod, "run_harness", _fake_run_harness)

    out_dir = tmp_path / "out"
    exit_code = harness_mod.main(
        [
            "--probe-queries", str(probe_path),
            "--output-dir", str(out_dir),
            "--embed-model-key", "bge-large-en-v1.5",
            "--collection", "surgagent_kb_v2__bge",
            "--hard-negatives", str(tmp_path / "does_not_exist.jsonl"),
        ]
    )

    assert exit_code == 0
    cfg = captured["config"]
    assert cfg["embed_model_key"] == "bge-large-en-v1.5"
    assert cfg["collection_name"] == "surgagent_kb_v2__bge"
