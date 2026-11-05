"""Hosted embedding server for the KB ablation (#83).

Serves every registry model from ``configs/kb/embedding_models.yaml`` over
HTTP so the ablation sweep can run on a remote GPU (RunPod, Lambda, a local
GPU workstation, ...) while the Mac stays the orchestrator. The client is
:class:`surgagent.knowledge_base.ingest.embed_registry.RemoteHTTPEmbedder`;
it sends raw texts and the server delegates to the *same* local backend the
Mac would have used, which keeps embeddings byte-identical across modes.

Protocol
--------
``POST /embed``
    Request::

        {
          "model_key": "bge-large-en-v1.5",
          "side": "doc" | "query",
          "texts": ["..."]
        }

    Response::

        {
          "embeddings": [[f32, ...], ...],
          "dim": 1024,
          "model_name": "BAAI/bge-large-en-v1.5",
          "truncation": {"total": N, "truncated": K, "max_length": 512}
        }

``GET /health``
    Liveness probe. Returns ``{"status": "ok", "models": [...]}``.

Authentication is optional: set ``EMBED_SERVER_API_KEY`` and every request
must carry ``Authorization: Bearer <key>``.

Deployment
----------
Any GPU host with Python 3.10+::

    pip install "fastapi>=0.110" "uvicorn[standard]" torch transformers \
        sentence-transformers pyyaml numpy requests pydantic
    git clone <repo>
    cd SurgAgentGym
    # Optional: export EMBED_SERVER_API_KEY=...
    uvicorn scripts.embed_server:app --host 0.0.0.0 --port 8080

Then from the Mac::

    python scripts/run_embedding_ablation.py \\
        --models bge-large-en-v1.5 e5-large-v2 \\
        --remote-endpoint http://<gpu-host>:8080 \\
        --remote-api-key-env EMBED_SERVER_API_KEY
"""

from __future__ import annotations

import base64
import binascii
from io import BytesIO
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

# Load ``embed_registry`` directly from its file so the server does not need
# to import the surgagent package (which pulls in gymnasium, qdrant-client,
# and other runtime deps that have no place on a GPU-only embedding host).
import importlib.util as _importlib_util

_EMBED_REGISTRY_PATH = (
    PROJECT_ROOT / "surgagent" / "knowledge_base" / "ingest" / "embed_registry.py"
)
_spec = _importlib_util.spec_from_file_location(
    "embed_registry_standalone", _EMBED_REGISTRY_PATH
)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Could not locate embed_registry at {_EMBED_REGISTRY_PATH}")
_embed_registry_mod = _importlib_util.module_from_spec(_spec)
# dataclasses needs the module registered in sys.modules to resolve
# ``cls.__module__`` during decoration.
sys.modules["embed_registry_standalone"] = _embed_registry_mod
_spec.loader.exec_module(_embed_registry_mod)

EmbedderProtocol = _embed_registry_mod.EmbedderProtocol
create_embedder = _embed_registry_mod.create_embedder
load_registry = _embed_registry_mod.load_registry
resolve_legacy_name = _embed_registry_mod.resolve_legacy_name


# Reranker registry is loaded the same way as the embedder one — direct
# file import so the GPU host stays free of the surgagent runtime deps.
_RERANK_REGISTRY_PATH = (
    PROJECT_ROOT / "surgagent" / "knowledge_base" / "rerank.py"
)
_rerank_spec = _importlib_util.spec_from_file_location(
    "rerank_standalone", _RERANK_REGISTRY_PATH
)
if _rerank_spec is None or _rerank_spec.loader is None:
    raise RuntimeError(f"Could not locate rerank module at {_RERANK_REGISTRY_PATH}")
_rerank_mod = _importlib_util.module_from_spec(_rerank_spec)
sys.modules["rerank_standalone"] = _rerank_mod
_rerank_spec.loader.exec_module(_rerank_mod)

RerankerProtocol = _rerank_mod.RerankerProtocol
create_reranker = _rerank_mod.create_reranker
load_reranker_registry = _rerank_mod.load_reranker_registry


_CACHE_LOCK = threading.Lock()
_EMBEDDER_CACHE: dict[tuple[str, str], EmbedderProtocol] = {}
_RERANKER_CACHE: dict[str, RerankerProtocol] = {}
MAX_IMAGE_BATCH_SIZE = 16
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_BASE64_CHARS = ((MAX_IMAGE_BYTES + 2) // 3) * 4 + 128


def _cache_key(model_key: str, side: str) -> tuple[str, str]:
    return (model_key, side)


def _get_embedder(model_key: str, side: str) -> EmbedderProtocol:
    """Load-once, share-across-requests. Torch models are expensive to build."""
    registry = load_registry()
    resolved = resolve_legacy_name(model_key)
    if resolved not in registry:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model_key {model_key!r} (resolved to {resolved!r}). "
                f"Available: {sorted(registry)}"
            ),
        )
    key = _cache_key(resolved, side)
    with _CACHE_LOCK:
        hit = _EMBEDDER_CACHE.get(key)
        if hit is not None:
            return hit
        spec = registry[resolved]
        embedder = create_embedder(spec, side=side)
        _EMBEDDER_CACHE[key] = embedder
        return embedder


def _get_reranker(model_key: str) -> RerankerProtocol:
    """Load-once, share-across-requests cross-encoder reranker."""
    try:
        registry = load_reranker_registry()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if model_key not in registry:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown reranker model_key {model_key!r}. "
                f"Available: {sorted(registry)}"
            ),
        )
    with _CACHE_LOCK:
        hit = _RERANKER_CACHE.get(model_key)
        if hit is not None:
            return hit
        spec = registry[model_key]
        reranker = create_reranker(spec)
        _RERANKER_CACHE[model_key] = reranker
        return reranker


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


def _require_api_key(
    authorization: str | None = Header(default=None),
) -> None:
    expected = os.environ.get("EMBED_SERVER_API_KEY")
    if not expected:
        return  # auth disabled
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization.split(None, 1)[1].strip()
    if token != expected:
        raise HTTPException(status_code=401, detail="invalid bearer token")


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------


class EmbedRequest(BaseModel):
    model_key: str = Field(..., description="Registry key (or legacy alias).")
    side: str = Field(..., description='"doc" or "query".')
    texts: list[str] = Field(..., min_length=1)


class ImageEmbedRequest(BaseModel):
    model_key: str = Field(..., description="Registry key (or legacy alias).")
    images_base64: list[str] = Field(
        ..., min_length=1, max_length=MAX_IMAGE_BATCH_SIZE
    )


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int
    model_name: str
    elapsed_sec: float
    truncation: dict[str, Any]


class RerankRequest(BaseModel):
    model_key: str = Field(..., description="Reranker registry key.")
    query: str = Field(..., min_length=1)
    docs: list[str] = Field(..., min_length=1)


class RerankResponse(BaseModel):
    scores: list[float]
    model_name: str
    elapsed_sec: float
    n_docs: int


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


app = FastAPI(title="SurgAgentGym embedding server", version="1.0.0")


@app.get("/health")
def health() -> dict[str, Any]:
    registry = load_registry()
    try:
        rerank_registry = load_reranker_registry()
        rerank_models = sorted(rerank_registry.keys())
    except FileNotFoundError:
        rerank_models = []
    return {
        "status": "ok",
        "auth_required": bool(os.environ.get("EMBED_SERVER_API_KEY")),
        "models": sorted(registry.keys()),
        "loaded": [f"{k[0]}:{k[1]}" for k in _EMBEDDER_CACHE.keys()],
        "rerankers": rerank_models,
        "rerankers_loaded": sorted(_RERANKER_CACHE.keys()),
    }


@app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(_require_api_key)])
def embed(req: EmbedRequest) -> EmbedResponse:
    if req.side not in {"doc", "query"}:
        raise HTTPException(status_code=400, detail="side must be 'doc' or 'query'")

    embedder = _get_embedder(req.model_key, req.side)
    trunc_before = (embedder.truncation.total, embedder.truncation.truncated)

    t0 = time.time()
    vectors = embedder.encode_batch(list(req.texts))
    elapsed = time.time() - t0

    trunc_after = (embedder.truncation.total, embedder.truncation.truncated)
    trunc_delta = {
        "total": trunc_after[0] - trunc_before[0],
        "truncated": trunc_after[1] - trunc_before[1],
        "max_length": embedder.truncation.max_length,
    }

    return EmbedResponse(
        embeddings=vectors.tolist(),
        dim=int(embedder.dim),
        model_name=embedder.spec.model_for(embedder.side),
        elapsed_sec=round(elapsed, 4),
        truncation=trunc_delta,
    )


@app.post(
    "/embed_image",
    response_model=EmbedResponse,
    dependencies=[Depends(_require_api_key)],
)
def embed_image(req: ImageEmbedRequest) -> EmbedResponse:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

    embedder = _get_embedder(req.model_key, "doc")
    encode_image_batch = getattr(embedder, "encode_image_batch", None)
    if encode_image_batch is None:
        raise HTTPException(
            status_code=400,
            detail=f"Model {req.model_key!r} does not support image embedding.",
        )

    images = []
    for value in req.images_base64:
        raw = value.split(",", 1)[1] if value.startswith("data:") else value
        raw = raw.strip()
        if len(raw) > MAX_IMAGE_BASE64_CHARS:
            raise HTTPException(
                status_code=413,
                detail=(
                    "Image payload is too large; "
                    f"max decoded size is {MAX_IMAGE_BYTES} bytes."
                ),
            )
        try:
            data = base64.b64decode(raw, validate=True)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "Image payload is too large; "
                        f"max decoded size is {MAX_IMAGE_BYTES} bytes."
                    ),
                )
            with Image.open(BytesIO(data)) as img:
                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ValueError("image has invalid dimensions")
                if width * height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Image dimensions are too large; "
                            f"max pixel count is {MAX_IMAGE_PIXELS}."
                        ),
                    )
                images.append(img.convert("RGB").copy())
        except HTTPException:
            raise
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")
        except Image.DecompressionBombError as exc:
            raise HTTPException(
                status_code=413,
                detail=f"Image dimensions are too large: {exc}",
            )
        except Exception as exc:  # noqa: BLE001 -- bad client payload
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")

    t0 = time.time()
    vectors = encode_image_batch(images)
    elapsed = time.time() - t0

    return EmbedResponse(
        embeddings=vectors.tolist(),
        dim=int(embedder.dim),
        model_name=embedder.spec.model_for(embedder.side),
        elapsed_sec=round(elapsed, 4),
        truncation={"total": len(images), "truncated": 0, "max_length": None},
    )


@app.post(
    "/rerank",
    response_model=RerankResponse,
    dependencies=[Depends(_require_api_key)],
)
def rerank(req: RerankRequest) -> RerankResponse:
    reranker = _get_reranker(req.model_key)
    t0 = time.time()
    scores = reranker.rerank(req.query, list(req.docs))
    elapsed = time.time() - t0
    return RerankResponse(
        scores=[float(s) for s in scores.tolist()],
        model_name=reranker.spec.model,
        elapsed_sec=round(elapsed, 4),
        n_docs=len(req.docs),
    )


def main() -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the KB embedding server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--preload",
        nargs="+",
        default=None,
        help="Registry keys to eagerly load (both doc and query sides).",
    )
    parser.add_argument(
        "--preload-side",
        choices=["both", "doc", "query"],
        default="both",
        help="Which embedder side(s) to preload for --preload models.",
    )
    parser.add_argument(
        "--preload-rerank",
        nargs="+",
        default=None,
        help="Reranker registry keys to eagerly load (e.g. bge-reranker-v2-m3).",
    )
    args = parser.parse_args()

    if args.preload:
        sides = ("doc", "query") if args.preload_side == "both" else (args.preload_side,)
        for key in args.preload:
            for side in sides:
                print(f"[preload] {key} side={side} ...")
                _get_embedder(key, side)
        print(f"[preload] done: {len(_EMBEDDER_CACHE)} embedders cached.")

    if args.preload_rerank:
        for key in args.preload_rerank:
            print(f"[preload] reranker {key} ...")
            _get_reranker(key)
        print(f"[preload] done: {len(_RERANKER_CACHE)} rerankers cached.")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
