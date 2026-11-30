"""Tutorial-video frames get an image vector in the jina-v4 space (App. D.3.2/D.3.4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from surgagent.knowledge_base.ingest.embed import embed_clip_frames

DIM = 8


class _FakeImageEmbedder:
    """Deterministic image encoder: frame k of the corpus -> unit vector e_k."""

    dim = DIM

    def __init__(self, frames: list[str]):
        self.index = {frame: i for i, frame in enumerate(frames)}
        self.calls: list[list[str]] = []

    def encode_image_batch(self, images: list[str]) -> np.ndarray:
        self.calls.append(list(images))
        out = np.zeros((len(images), DIM), dtype=np.float32)
        for row, image in enumerate(images):
            out[row, self.index[str(image)]] = 1.0
        return out


def _frames(prefix: str, n: int) -> list[str]:
    return [f"{prefix}/{i}.jpg" for i in range(n)]


def test_clip_vector_is_the_normalised_mean_of_the_shown_frames(tmp_path: Path) -> None:
    six, two = _frames("a", 6), _frames("b", 2)
    embedder = _FakeImageEmbedder(six + two)  # e0..e5 for clip a, e6/e7 for clip b
    items = [
        {"item_id": "clip_a", "image_paths": six},
        {"item_id": "clip_b", "image_paths": two},
        {"item_id": "clip_none", "image_paths": []},
    ]

    report = embed_clip_frames(items, tmp_path, embedder, frames_per_clip=4, batch_size=3)

    ids = json.loads((tmp_path / "image_item_ids.json").read_text())
    matrix = np.load(tmp_path / "image_embeddings.npy")
    assert ids == ["clip_a", "clip_b"]  # clips without frames get no vector
    assert report["num_items"] == 2 and matrix.shape == (2, DIM)

    # 4 of 6 frames, picked like retrieve(): indices 0, 1, 3, 5
    expected_a = np.zeros(DIM, dtype=np.float32)
    expected_a[[0, 1, 3, 5]] = 0.5
    np.testing.assert_allclose(matrix[0], expected_a, atol=1e-6)
    expected_b = np.zeros(DIM, dtype=np.float32)
    expected_b[[6, 7]] = 1 / np.sqrt(2)
    np.testing.assert_allclose(matrix[1], expected_b, atol=1e-6)
    # frames were batched across clip boundaries
    assert [len(call) for call in embedder.calls] == [3, 3]


def test_text_only_embedder_is_rejected(tmp_path: Path) -> None:
    class _TextOnly:
        dim = DIM

    with pytest.raises(RuntimeError, match="image side"):
        embed_clip_frames([{"item_id": "x", "image_paths": ["f.jpg"]}], tmp_path, _TextOnly())


def _base_index(data_root: Path, *, with_image_space: bool) -> Path:
    from surgagent.knowledge_base.ingest.index import build_index, default_index_dir

    derived = data_root / "derived" / "guidelines"
    derived.mkdir(parents=True)
    item = {"item_id": "table__a", "source_id": "books", "source_type": "textbook",
            "element_type": "table", "text": "Table 1. Critical view of safety criteria."}
    (derived / "page_items.jsonl").write_text(json.dumps(item) + "\n", encoding="utf-8")
    (derived / "item_ids.json").write_text(json.dumps(["table__a"]), encoding="utf-8")
    np.save(str(derived / "embeddings.npy"), np.ones((1, DIM), dtype=np.float32))
    if with_image_space:
        (derived / "image_item_ids.json").write_text(json.dumps(["table__a"]), encoding="utf-8")
        np.save(str(derived / "image_embeddings.npy"), np.ones((1, DIM), dtype=np.float32))
    build_index(data_root=data_root)
    return default_index_dir(data_root)


def _tutorial_artifacts(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True)
    item = {"item_id": "tut__a", "source_id": "tutorial_video", "source_type": "tutorial_video",
            "text": "The surgeon retracts the gallbladder fundus.", "image_paths": ["f.jpg"]}
    (out_dir / "items.jsonl").write_text(json.dumps(item) + "\n", encoding="utf-8")
    (out_dir / "item_ids.json").write_text(json.dumps(["tut__a"]), encoding="utf-8")
    np.save(str(out_dir / "embeddings.npy"), np.ones((1, DIM), dtype=np.float32))
    (out_dir / "image_item_ids.json").write_text(json.dumps(["tut__a"]), encoding="utf-8")
    image = np.zeros((1, DIM), dtype=np.float32)
    image[0, 2] = 1.0
    np.save(str(out_dir / "image_embeddings.npy"), image)
    return {
        "items_path": out_dir / "items.jsonl",
        "embeddings_path": out_dir / "embeddings.npy",
        "item_ids_path": out_dir / "item_ids.json",
        "image_embeddings_path": out_dir / "image_embeddings.npy",
        "image_item_ids_path": out_dir / "image_item_ids.json",
    }


def test_append_writes_the_clip_image_vector(tmp_path: Path) -> None:
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient

    from surgagent.knowledge_base.ingest.index import DEFAULT_COLLECTION, append_to_index
    from surgagent.knowledge_base.qdrant_kb import _qdrant_point_id
    from surgagent.knowledge_base.surgknow import VECTOR_IMAGE

    index_dir = _base_index(tmp_path / "kb", with_image_space=True)
    manifest = append_to_index(index_path=index_dir, **_tutorial_artifacts(tmp_path / "tut"))
    assert manifest["num_image_embeddings"] == 1

    client = QdrantClient(path=str(index_dir / "qdrant"))
    try:
        [point] = client.retrieve(
            DEFAULT_COLLECTION, ids=[_qdrant_point_id("tut__a")], with_vectors=True, with_payload=True
        )
        assert point.payload["image_embedding_ready"] is True
        assert int(np.argmax(point.vector[VECTOR_IMAGE])) == 2
    finally:
        client.close()


def test_append_requires_an_image_vector_space(tmp_path: Path) -> None:
    pytest.importorskip("qdrant_client")
    from surgagent.knowledge_base.ingest.index import append_to_index

    index_dir = _base_index(tmp_path / "kb", with_image_space=False)
    with pytest.raises(ValueError, match="no 'image' vector space"):
        append_to_index(index_path=index_dir, **_tutorial_artifacts(tmp_path / "tut"))
