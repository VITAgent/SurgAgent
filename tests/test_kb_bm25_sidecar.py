"""A populated KB must not silently fall back to dense-only retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from surgagent.knowledge_base.ingest.index import build_index, default_index_dir  # noqa: E402
from surgagent.knowledge_base.qdrant_kb import QdrantKnowledgeBase, _default_index_root  # noqa: E402


def _build_tiny_index(data_root: Path) -> Path:
    derived = data_root / "derived" / "guidelines"
    derived.mkdir(parents=True)
    items = [
        {"item_id": "doc__a", "source_id": "books", "source_type": "textbook",
         "text": "The critical view of safety has three criteria."},
        {"item_id": "doc__b", "source_id": "sages_guidelines", "source_type": "guideline",
         "text": "Obtain the critical view of safety before clipping."},
    ]
    with (derived / "page_items.jsonl").open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")
    (derived / "item_ids.json").write_text(json.dumps([i["item_id"] for i in items]), encoding="utf-8")
    np.save(str(derived / "embeddings.npy"), np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    build_index(data_root=data_root)
    return default_index_dir(data_root)


def _config(index_dir: Path) -> dict:
    # A remote query encoder is constructed lazily, so no model is loaded.
    return {
        "path": str(index_dir / "qdrant"),
        "index_path": str(index_dir),
        "remote_endpoint": "http://127.0.0.1:9",
    }


def test_missing_bm25_sidecar_is_an_error(tmp_path: Path) -> None:
    index_dir = _build_tiny_index(tmp_path)

    kb = QdrantKnowledgeBase(config=_config(index_dir))
    assert kb.info()["records"] == 2
    kb.close()

    (index_dir / "bm25_tokens.json").unlink()
    with pytest.raises(FileNotFoundError, match="bm25_tokens.json"):
        QdrantKnowledgeBase(config=_config(index_dir))


def test_index_path_can_be_set_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SURGAGENT_KB_INDEX_PATH", str(tmp_path / "index"))
    assert _default_index_root() == tmp_path / "index"
