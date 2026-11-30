"""Unit tests for the embedding-model registry (#83).

All tests are network-free: they exercise the YAML loader, spec validation,
legacy-name resolution, prefix/pooling wiring, and truncation accounting.
Actual model downloads live in the ablation sweep script (separate commit).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import numpy as np

from surgagent.knowledge_base.ingest.embed_registry import (
    EmbeddingModelSpec,
    JinaV4Embedder,
    RemoteHTTPEmbedder,
    TruncationStats,
    _parse_spec,
    create_embedder,
    load_registry,
    resolve_legacy_name,
)


# ---------------------------------------------------------------------------
# Shipped registry
# ---------------------------------------------------------------------------


def test_shipped_registry_loads_and_has_required_entries() -> None:
    registry = load_registry()
    for key in ("medcpt", "bge-large-en-v1.5", "e5-large-v2", "openai-small"):
        assert key in registry, f"registry missing required entry {key!r}"


def test_medcpt_spec_is_asymmetric_and_cls_pooled() -> None:
    spec = load_registry()["medcpt"]
    assert spec.backend == "hf-cls"
    assert spec.query_model and spec.query_model != spec.doc_model
    assert spec.doc_prefix == "" and spec.query_prefix == ""
    assert spec.model_for("doc") == "ncbi/MedCPT-Article-Encoder"
    assert spec.model_for("query") == "ncbi/MedCPT-Query-Encoder"


def test_e5_spec_has_both_prefixes() -> None:
    spec = load_registry()["e5-large-v2"]
    assert spec.doc_prefix == "passage: "
    assert spec.query_prefix == "query: "


def test_bge_spec_has_query_only_prefix() -> None:
    spec = load_registry()["bge-large-en-v1.5"]
    assert spec.doc_prefix == ""
    assert spec.query_prefix.startswith("Represent this sentence")


def test_openai_small_has_no_max_length() -> None:
    spec = load_registry()["openai-small"]
    assert spec.backend == "openai"
    assert spec.max_length is None


# ---------------------------------------------------------------------------
# Spec parser validation
# ---------------------------------------------------------------------------


def test_parse_spec_rejects_unsupported_backend() -> None:
    with pytest.raises(ValueError, match="unsupported backend"):
        _parse_spec("bogus", {"backend": "magic", "doc_model": "x/y", "dim": 8})


def test_parse_spec_rejects_missing_doc_model() -> None:
    with pytest.raises(ValueError, match="missing 'doc_model'"):
        _parse_spec("bogus", {"backend": "hf-cls", "dim": 8})


def test_parse_spec_rejects_non_positive_dim() -> None:
    with pytest.raises(ValueError, match="'dim' must be positive"):
        _parse_spec("bogus", {"backend": "hf-cls", "doc_model": "x/y", "dim": 0})


def test_parse_spec_preserves_extras() -> None:
    spec = _parse_spec(
        "bogus",
        {
            "backend": "hf-cls",
            "doc_model": "x/y",
            "dim": 8,
            "max_length": 16,
            "custom_key": "kept-for-future-backends",
        },
    )
    assert spec.extras == {"custom_key": "kept-for-future-backends"}


# ---------------------------------------------------------------------------
# Spec helpers
# ---------------------------------------------------------------------------


def _symmetric_spec() -> EmbeddingModelSpec:
    return _parse_spec(
        "symmetric",
        {"backend": "hf-mean", "doc_model": "x/y", "dim": 16, "max_length": 32},
    )


def test_model_for_symmetric_defaults_to_doc() -> None:
    spec = _symmetric_spec()
    assert spec.model_for("doc") == "x/y"
    assert spec.model_for("query") == "x/y"


def test_model_for_rejects_unknown_side() -> None:
    spec = _symmetric_spec()
    with pytest.raises(ValueError):
        spec.model_for("both")


def test_prefix_for_returns_empty_when_unset() -> None:
    spec = _symmetric_spec()
    assert spec.prefix_for("doc") == ""
    assert spec.prefix_for("query") == ""


# ---------------------------------------------------------------------------
# Custom registry via tmp_path
# ---------------------------------------------------------------------------


def test_custom_registry_yaml(tmp_path: Path) -> None:
    yaml_text = """\
custom-model:
  backend: hf-mean
  doc_model: intfloat/multilingual-e5-small
  dim: 384
  max_length: 512
  doc_prefix: "passage: "
  query_prefix: "query: "
  normalize: true
  license: MIT
"""
    path = tmp_path / "registry.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    registry = load_registry(path)
    assert list(registry) == ["custom-model"]
    spec = registry["custom-model"]
    assert spec.backend == "hf-mean"
    assert spec.doc_prefix == "passage: "


def test_load_registry_raises_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_registry(tmp_path / "does-not-exist.yaml")


# ---------------------------------------------------------------------------
# Legacy alias resolution
# ---------------------------------------------------------------------------


def test_legacy_aliases_map_to_current_keys() -> None:
    assert resolve_legacy_name("medcpt") == "medcpt"
    assert resolve_legacy_name("text-embedding-3") == "openai-small"
    assert resolve_legacy_name("text-embedding-3-small") == "openai-small"
    assert resolve_legacy_name("text-embedding-3-large") == "openai-large"
    assert resolve_legacy_name("sentence-transformers") == "all-mpnet-base-v2"
    assert resolve_legacy_name("jina-v4") == "jina-v4"


def test_legacy_name_passes_through_for_unknown_input() -> None:
    assert resolve_legacy_name("some-new-registry-key") == "some-new-registry-key"


# ---------------------------------------------------------------------------
# Truncation stats
# ---------------------------------------------------------------------------


def test_truncation_rate_rounds_to_four_decimals() -> None:
    stats = TruncationStats(total=3, truncated=1, max_length=512)
    assert stats.truncation_rate == pytest.approx(0.3333, abs=1e-4)


def test_truncation_rate_zero_when_empty() -> None:
    stats = TruncationStats()
    assert stats.truncation_rate == 0.0
    assert stats.as_dict()["truncated"] == 0


def test_truncation_as_dict_exposes_max_length() -> None:
    stats = TruncationStats(total=10, truncated=0, max_length=8192)
    out = stats.as_dict()
    assert out["max_length"] == 8192
    assert out["truncation_rate"] == 0.0


# ---------------------------------------------------------------------------
# RemoteHTTPEmbedder (mocked HTTP)
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:  # pragma: no cover - success path
        return None

    def json(self) -> dict:
        return self._payload


def _medcpt_spec() -> EmbeddingModelSpec:
    return load_registry()["medcpt"]


def test_remote_embedder_posts_expected_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _medcpt_spec()
    captured: dict[str, object] = {}

    def fake_post(url, json, headers, timeout):  # noqa: ANN001 -- requests signature
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = dict(headers)
        captured["timeout"] = timeout
        vectors = np.zeros((len(json["texts"]), spec.dim), dtype=np.float32).tolist()
        return _FakeResponse(
            {
                "embeddings": vectors,
                "dim": spec.dim,
                "model_name": spec.model_for("doc"),
                "truncation": {"total": len(json["texts"]), "truncated": 1, "max_length": spec.max_length},
            }
        )

    import requests

    monkeypatch.setattr(requests, "post", fake_post)

    embedder = RemoteHTTPEmbedder(
        spec,
        endpoint_url="https://gpu.example.com/",
        side="doc",
        api_key="s3cret",
    )
    out = embedder.encode_batch(["alpha", "beta"])

    assert out.shape == (2, spec.dim)
    assert captured["url"] == "https://gpu.example.com/embed"
    assert captured["json"]["model_key"] == "medcpt"
    assert captured["json"]["side"] == "doc"
    assert captured["headers"]["Authorization"] == "Bearer s3cret"
    assert embedder.truncation.total == 2
    assert embedder.truncation.truncated == 1


def test_remote_embedder_posts_image_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from PIL import Image

    spec = load_registry()["jina-v4"]
    image_path = tmp_path / "figure.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(image_path)
    captured: dict[str, object] = {}

    def fake_post(url, json, headers, timeout):  # noqa: ANN001 -- requests signature
        captured["url"] = url
        captured["json"] = json
        vectors = np.zeros((len(json["images_base64"]), spec.dim), dtype=np.float32).tolist()
        return _FakeResponse(
            {
                "embeddings": vectors,
                "dim": spec.dim,
                "model_name": spec.model_for("doc"),
                "truncation": {"total": len(json["images_base64"]), "truncated": 0, "max_length": None},
            }
        )

    import requests

    monkeypatch.setattr(requests, "post", fake_post)

    embedder = RemoteHTTPEmbedder(spec, endpoint_url="https://gpu.example.com/")
    out = embedder.encode_image_batch([image_path])

    assert out.shape == (1, spec.dim)
    assert captured["url"] == "https://gpu.example.com/embed_image"
    assert captured["json"]["model_key"] == "jina-v4"
    assert len(captured["json"]["images_base64"]) == 1


def test_jina_v4_image_batch_uses_shared_dim_and_normalizes(tmp_path: Path) -> None:
    pytest.importorskip("torch")  # encode_image_batch stacks tensors with torch
    from PIL import Image

    spec = load_registry()["jina-v4"]
    image_path = tmp_path / "figure.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(image_path)

    class _FakeJinaModel:
        def encode_image(self, *, images, task):  # noqa: ANN001
            assert len(images) == 1
            assert task == "retrieval"
            vec = np.zeros((1, spec.dim), dtype=np.float32)
            vec[0, 0] = 3.0
            vec[0, 1] = 4.0
            return vec

    embedder = JinaV4Embedder.__new__(JinaV4Embedder)
    embedder.spec = spec
    embedder.side = "doc"
    embedder.dim = spec.dim
    embedder._model = _FakeJinaModel()

    out = embedder.encode_image_batch([image_path])

    assert out.shape == (1, spec.dim)
    assert out[0, 0] == pytest.approx(0.6)
    assert out[0, 1] == pytest.approx(0.8)


def test_remote_embedder_rejects_wrong_row_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _medcpt_spec()

    def fake_post(url, json, headers, timeout):  # noqa: ANN001
        return _FakeResponse(
            {"embeddings": [[0.0] * spec.dim], "truncation": {}}
        )

    import requests

    monkeypatch.setattr(requests, "post", fake_post)
    embedder = RemoteHTTPEmbedder(spec, endpoint_url="https://x", side="query")
    with pytest.raises(ValueError, match="Server returned"):
        embedder.encode_batch(["a", "b"])


def test_create_embedder_routes_to_remote_when_endpoint_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _medcpt_spec()
    embedder = create_embedder(
        spec,
        side="doc",
        remote_endpoint="http://localhost:9999",
    )
    assert isinstance(embedder, RemoteHTTPEmbedder)
    # Should NOT instantiate any local torch model.
    assert not hasattr(embedder, "model")
