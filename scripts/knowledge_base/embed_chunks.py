"""Unified text + image embedding for KB chunk JSONL files.

Processes both tutorial_video and case_record sources, writing embedding
fields per row:

  ``embedding``       — 768-dim L2-normalised text vector (all-mpnet-base-v2)
  ``image_embedding`` — 1024-dim L2-normalised image vector (CLIP ViT-H/14)

Use ``--modality`` to compute only text, only image, or both (default).

Image paths are resolved differently per source type:
  tutorial_video — ``frame_ids`` list (local keyframe paths, populated by
                   keyframe extraction); paths are relative to
                   ``--tutorial-data-root``. Up to ``--n-frames`` are uniformly
                   sampled and average-pooled per chunk.
  case_record    — ``url`` field treated as a single image path relative to
                   ``--case-data-root``.

Rows with no valid image frames receive an all-zero ``image_embedding``.

Merged outputs:
  tutorial_chunks_embedded.jsonl  (all tutorial sources combined)
  case_chunks_embedded.jsonl      (all case-record sources combined)

Examples:
    # Dry-run both source types (text + image)
    python scripts/knowledge_base/embed_chunks.py --source-type all --dry-run

    # Tutorial videos only (full run, both modalities)
    python scripts/knowledge_base/embed_chunks.py --source-type tutorial

    # Case records only
    python scripts/knowledge_base/embed_chunks.py --source-type case --case-data-root data/

    # Text embeddings only (skip image encoder)
    python scripts/knowledge_base/embed_chunks.py --modality text

    # Image embeddings only (skip text encoder)
    python scripts/knowledge_base/embed_chunks.py --modality image --source-type case

    # Custom inputs
    python scripts/knowledge_base/embed_chunks.py \\
        --source-type tutorial \\
        --input raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl

Outputs mirror the chunks/ directory structure under embeddings/:
    raw_data/knowledge_base/embeddings/case_record/cholec80_chunks.npz
    raw_data/knowledge_base/embeddings/tutorial_video/surglavi_chunks.npz

Each .npz contains named arrays:  text (N, 768)  and/or  image (N, 1024).
Row i in the .npz corresponds to row i in the paired .jsonl.
Text model: ncbi/MedCPT-Article-Encoder (768-dim).
Image model: CLIP ViT-H-14 / laion2b_s32b_b79k (1024-dim).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent

_TEXT_MODEL = "ncbi/MedCPT-Article-Encoder"
_IMAGE_MODEL_NAME = "ViT-H-14"
_IMAGE_MODEL_PRETRAINED = "laion2b_s32b_b79k"
_TEXT_DIM = 768
_IMAGE_DIM = 1024
_DEFAULT_TEXT_BATCH = 128
_DEFAULT_IMAGE_BATCH = 32
_DEFAULT_N_FRAMES = 3
_DRY_RUN_LIMIT = 5

_TUTORIAL_INPUTS = [
    "raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl",
]
_CASE_INPUTS = [
    "raw_data/knowledge_base/chunks/case_record/autolaparo_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/cataract_101_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/cataracts_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/cholec80_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/cholec80_cvs_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/cholect50_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/grasp_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/heichole_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/heico_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/multibypass140_chunks.jsonl",
    "raw_data/knowledge_base/chunks/case_record/pitvis_chunks.jsonl",
]
_DEFAULT_OUTPUT_DIR = "raw_data/knowledge_base/embeddings"
_DEFAULT_CASE_DATA_ROOT = "data"
_DEFAULT_TUTORIAL_DATA_ROOT = "."


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _resolve(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Text encoder
# ---------------------------------------------------------------------------


class _TextEncoder:
    """sentence-transformers (preferred) with HF transformers fallback."""

    def __init__(self, model_name: str) -> None:
        self._st_model = None
        self._hf_model = None
        self._hf_tokenizer = None
        self._device = "cpu"
        self._load(model_name)

    def _load(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            print(f"[text] Loading via sentence-transformers: {model_name}", file=sys.stderr)
            self._st_model = SentenceTransformer(model_name)
            return
        except ImportError:
            pass

        import torch
        from transformers import AutoModel, AutoTokenizer

        print(f"[text] Loading via transformers: {model_name}", file=sys.stderr)
        self._hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._hf_model = AutoModel.from_pretrained(model_name)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._hf_model = self._hf_model.to(self._device)
        self._hf_model.eval()
        print(f"[text] Device: {self._device}", file=sys.stderr)

    def encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        if self._st_model is not None:
            return np.asarray(
                self._st_model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=True,
                ),
                dtype=np.float32,
            )

        import torch

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self._hf_tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                out = self._hf_model(**enc)
            # CLS token pooling — required by MedCPT and most BERT retrieval models.
            vecs = out.last_hidden_state[:, 0, :].cpu().numpy()
            norms = np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-9)
            all_vecs.append(vecs / norms)
            print(
                f"\r[text]   {min(start + batch_size, len(texts))}/{len(texts)}",
                end="",
                file=sys.stderr,
            )
        print(file=sys.stderr)
        return np.vstack(all_vecs).astype(np.float32)


# ---------------------------------------------------------------------------
# Image encoder
# ---------------------------------------------------------------------------


class _ImageEncoder:
    """CLIP ViT-H/14 (LAION-2B), lazy-loaded."""

    def __init__(self) -> None:
        self._model: Any = None
        self._preprocess: Any = None
        self._device = "cpu"

    def load(self) -> None:
        try:
            import open_clip
        except ImportError as exc:
            raise ImportError(
                "open-clip-torch is required for image embedding. "
                "Install with: pip install open-clip-torch"
            ) from exc
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[image] Loading CLIP {_IMAGE_MODEL_NAME} on {self._device}...", file=sys.stderr)
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            _IMAGE_MODEL_NAME, pretrained=_IMAGE_MODEL_PRETRAINED
        )
        self._model = self._model.to(self._device)
        self._model.eval()
        print(f"[image] CLIP {_IMAGE_MODEL_NAME} ready.", file=sys.stderr)

    def _encode_paths(self, paths: list[Path], batch_size: int) -> np.ndarray:
        """Encode a flat list of image paths → (N, 1024) float32, L2-normalised."""
        import torch
        from PIL import Image

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            tensors = []
            valid: list[bool] = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    tensors.append(self._preprocess(img))
                    valid.append(True)
                except Exception:
                    print(f"\n[image] WARNING: cannot load {p}, using zeros.", file=sys.stderr)
                    tensors.append(torch.zeros(3, 224, 224))
                    valid.append(False)
            batch = torch.stack(tensors).to(self._device)
            with torch.no_grad():
                feats = self._model.encode_image(batch)
            vecs = feats.cpu().numpy().astype(np.float32)
            for i, ok in enumerate(valid):
                if ok:
                    norm = float(np.linalg.norm(vecs[i]))
                    if norm > 1e-9:
                        vecs[i] /= norm
                else:
                    vecs[i] = np.zeros(_IMAGE_DIM, dtype=np.float32)
            all_vecs.append(vecs)
            print(
                f"\r[image]   {min(start + batch_size, len(paths))}/{len(paths)}",
                end="",
                file=sys.stderr,
            )
        print(file=sys.stderr)
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, _IMAGE_DIM), dtype=np.float32)

    def encode_rows(
        self, all_frame_paths: list[list[Path]], batch_size: int
    ) -> np.ndarray:
        """Encode per-row frame lists → (N_rows, 1024), average-pooled per row."""
        n_rows = len(all_frame_paths)
        result = np.zeros((n_rows, _IMAGE_DIM), dtype=np.float32)

        flat_row_idx: list[int] = []
        flat_paths: list[Path] = []
        for i, paths in enumerate(all_frame_paths):
            for p in paths:
                flat_row_idx.append(i)
                flat_paths.append(p)

        if not flat_paths:
            return result

        flat_vecs = self._encode_paths(flat_paths, batch_size)

        counts = np.zeros(n_rows, dtype=np.float32)
        for i, row_idx in enumerate(flat_row_idx):
            result[row_idx] += flat_vecs[i]
            counts[row_idx] += 1

        for i in range(n_rows):
            if counts[i] > 0:
                v = result[i] / counts[i]
                norm = float(np.linalg.norm(v))
                result[i] = v / norm if norm > 1e-9 else v

        return result


# ---------------------------------------------------------------------------
# Frame path resolution
# ---------------------------------------------------------------------------


def _sample_frame_paths(frame_ids: list[str], n: int) -> list[Path]:
    """Uniformly sample up to n non-empty paths from frame_ids."""
    valid = [f for f in frame_ids if f]
    if not valid:
        return []
    if len(valid) <= n:
        return [Path(f) for f in valid]
    step = len(valid) / n
    return [Path(valid[int(i * step)]) for i in range(n)]


def _image_paths_for_row(
    row: dict[str, Any],
    source_type: str,
    data_root: Path,
    n_frames: int,
) -> list[Path]:
    if source_type == "tutorial_video":
        raw_paths = _sample_frame_paths(row.get("frame_ids", []), n_frames)
        # frame_ids are relative to data_root; prepend it when the path is not absolute.
        return [data_root / p if not p.is_absolute() else p for p in raw_paths]
    # case_record: url is a single image path relative to data_root
    url = str(row.get("url", "")).strip()
    if url:
        return [data_root / url]
    return []


# ---------------------------------------------------------------------------
# Per-file embedding
# ---------------------------------------------------------------------------


def embed_file(
    input_path: Path,
    output_path: Path,
    text_enc: _TextEncoder | None,
    image_enc: _ImageEncoder | None,
    *,
    source_type: str,
    data_root: Path,
    n_frames: int,
    text_batch: int,
    image_batch: int,
    dry_run: bool,
) -> dict[str, Any]:
    rows = _read_jsonl(input_path)
    if dry_run:
        rows = rows[:_DRY_RUN_LIMIT]

    text_elapsed = 0.0
    text_vecs: np.ndarray | None = None
    if text_enc is not None:
        texts = [str(row.get("transcript", "")) for row in rows]
        print(f"[text]   encoding {len(rows)} transcripts...", file=sys.stderr)
        t0 = time.perf_counter()
        text_vecs = text_enc.encode(texts, text_batch)
        text_elapsed = round(time.perf_counter() - t0, 2)

    image_elapsed = 0.0
    image_vecs: np.ndarray | None = None
    n_with_frames = 0
    if image_enc is not None:
        all_frame_paths = [
            _image_paths_for_row(row, source_type, data_root, n_frames) for row in rows
        ]
        n_with_frames = sum(1 for p in all_frame_paths if p)
        print(
            f"[image]  encoding {n_with_frames}/{len(rows)} rows with frames...",
            file=sys.stderr,
        )
        t0 = time.perf_counter()
        image_vecs = image_enc.encode_rows(all_frame_paths, image_batch)
        image_elapsed = round(time.perf_counter() - t0, 2)

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        if text_vecs is not None:
            arrays["text"] = text_vecs
        if image_vecs is not None:
            arrays["image"] = image_vecs
        np.savez_compressed(output_path, **arrays)

    return {
        "input": str(input_path),
        "output": str(output_path) if not dry_run else "(dry-run)",
        "chunks": len(rows),
        "chunks_with_frames": n_with_frames,
        "text_elapsed_sec": text_elapsed,
        "image_elapsed_sec": image_elapsed,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified text + image embedding for KB chunk JSONL files."
    )
    parser.add_argument(
        "--source-type",
        choices=["tutorial", "case", "all"],
        default="all",
        help="Which source type to embed (default: all)",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        metavar="JSONL",
        default=None,
        help="Override input files (overrides --source-type defaults)",
    )
    parser.add_argument(
        "--output-dir",
        default=_DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {_DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "Deprecated alias for --case-data-root. Kept for older commands; "
            "tutorial paths always use --tutorial-data-root."
        ),
    )
    parser.add_argument(
        "--case-data-root",
        default=None,
        help=f"Root for case-record image paths (default: {_DEFAULT_CASE_DATA_ROOT})",
    )
    parser.add_argument(
        "--tutorial-data-root",
        default=_DEFAULT_TUTORIAL_DATA_ROOT,
        help=(
            "Root for tutorial frame_ids and video paths "
            f"(default: {_DEFAULT_TUTORIAL_DATA_ROOT}, the repo root)"
        ),
    )
    parser.add_argument(
        "--text-model",
        default=_TEXT_MODEL,
        help=f"Text encoder model (default: {_TEXT_MODEL})",
    )
    parser.add_argument(
        "--text-batch-size",
        type=int,
        default=_DEFAULT_TEXT_BATCH,
    )
    parser.add_argument(
        "--image-batch-size",
        type=int,
        default=_DEFAULT_IMAGE_BATCH,
    )
    parser.add_argument(
        "--n-frames",
        type=int,
        default=_DEFAULT_N_FRAMES,
        help="Max frames to sample per tutorial chunk for image embedding (default: 3)",
    )
    parser.add_argument(
        "--modality",
        choices=["text", "image", "all"],
        default="all",
        help="Which embeddings to compute: text only, image only, or both (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=f"Process only the first {_DRY_RUN_LIMIT} rows per file; do not write output",
    )
    return parser


def _plan(args: argparse.Namespace) -> list[tuple[list[Path], str]]:
    """Return [(input_paths, source_type_str), ...]."""
    if args.input:
        if args.source_type == "all":
            raise ValueError("Specify --source-type tutorial or case when using --input")
        st = "tutorial_video" if args.source_type == "tutorial" else "case_record"
        return [([_resolve(p) for p in args.input], st)]

    groups: list[tuple[list[Path], str]] = []
    if args.source_type in {"tutorial", "all"}:
        groups.append(([_resolve(p) for p in _TUTORIAL_INPUTS], "tutorial_video"))
    if args.source_type in {"case", "all"}:
        groups.append(([_resolve(p) for p in _CASE_INPUTS], "case_record"))
    return groups


def run(args: argparse.Namespace) -> None:
    output_dir = _resolve(args.output_dir)
    case_data_root_raw = args.case_data_root or args.data_root or _DEFAULT_CASE_DATA_ROOT
    case_data_root = _resolve(case_data_root_raw)
    tutorial_data_root = _resolve(args.tutorial_data_root)
    groups = _plan(args)

    text_enc = _TextEncoder(args.text_model) if args.modality in ("text", "all") else None
    image_enc: _ImageEncoder | None = None
    if args.modality in ("image", "all"):
        image_enc = _ImageEncoder()
        image_enc.load()

    all_stats: list[dict[str, Any]] = []
    total_start = time.perf_counter()

    for input_paths, source_type in groups:
        missing = [p for p in input_paths if not p.exists()]
        if missing:
            for p in missing:
                print(f"[embed] ERROR: not found: {p}", file=sys.stderr)
            sys.exit(1)

        print(f"\n{'='*60}", file=sys.stderr)
        print(f"[embed] Source type: {source_type}", file=sys.stderr)
        data_root = tutorial_data_root if source_type == "tutorial_video" else case_data_root
        print(f"[embed] Data root: {data_root}", file=sys.stderr)

        for input_path in input_paths:
            output_path = output_dir / source_type / f"{input_path.stem}.npz"
            print(f"\n[embed] {input_path.name} → {output_path}", file=sys.stderr)

            stats = embed_file(
                input_path,
                output_path,
                text_enc,
                image_enc,
                source_type=source_type,
                data_root=data_root,
                n_frames=args.n_frames,
                text_batch=args.text_batch_size,
                image_batch=args.image_batch_size,
                dry_run=args.dry_run,
            )
            all_stats.append(stats)
            print(
                f"[embed]   {stats['chunks']} chunks | "
                f"text {stats['text_elapsed_sec']}s | "
                f"image {stats['image_elapsed_sec']}s",
                file=sys.stderr,
            )

    total_elapsed = round(time.perf_counter() - total_start, 2)
    summary: dict[str, Any] = {
        "modality": args.modality,
        "text_model": args.text_model if args.modality in ("text", "all") else None,
        "image_model": f"{_IMAGE_MODEL_NAME}/{_IMAGE_MODEL_PRETRAINED}" if args.modality in ("image", "all") else None,
        "case_data_root": str(case_data_root),
        "tutorial_data_root": str(tutorial_data_root),
        "n_frames": args.n_frames,
        "dry_run": args.dry_run,
        "total_elapsed_sec": total_elapsed,
        "files": all_stats,
    }

    if not args.dry_run:
        stats_path = output_dir / "embed_stats.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        with stats_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        print(f"\n[embed] Stats → {stats_path}", file=sys.stderr)
    else:
        print("\n[embed] Dry-run summary:", file=sys.stderr)
        print(json.dumps(summary, indent=2), file=sys.stderr)

    total_chunks = sum(s["chunks"] for s in all_stats)
    print(f"[embed] Done. {total_chunks} chunks in {total_elapsed}s.", file=sys.stderr)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
