"""DEPRECATED — use embed_chunks.py with ``--modality image`` instead.

Equivalent replacement commands:

    # Full run (all case-record files, image embeddings only)
    python scripts/knowledge_base/embed_chunks.py --modality image --source-type case

    # Custom inputs
    python scripts/knowledge_base/embed_chunks.py --modality image --source-type case \\
        --input raw_data/knowledge_base/chunks/case_record/cholect50_chunks.jsonl \\
                raw_data/knowledge_base/chunks/case_record/heichole_chunks.jsonl \\
        --case-data-root data/

    # Dry-run
    python scripts/knowledge_base/embed_chunks.py --modality image --source-type case --dry-run

This script will be removed in a future cleanup pass.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent

_DEFAULT_INPUTS = [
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
_DEFAULT_DATA_ROOT = "data"
_DEFAULT_BATCH_SIZE = 32
_DRY_RUN_LIMIT = 3
_IMAGE_DIM = 512


# ---------------------------------------------------------------------------
# BiomedCLIP encoder
# ---------------------------------------------------------------------------


class _ImageEncoder:
    """BiomedCLIP ViT-B/16 vision encoder."""

    MODEL_TAG = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_B-16_224"

    def __init__(self) -> None:
        self._model: Any = None
        self._preprocess: Any = None
        self._device = "cpu"

    def load(self) -> None:
        try:
            import open_clip  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "open-clip-torch is required. Install it with: pip install open-clip-torch"
            ) from exc
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[image-embed] Loading BiomedCLIP on {self._device}...", file=sys.stderr)
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(self.MODEL_TAG)
        self._model = self._model.to(self._device)
        self._model.eval()
        print("[image-embed] BiomedCLIP loaded.", file=sys.stderr)

    def encode_batch(self, image_paths: list[Path]) -> "list[list[float]]":
        import numpy as np
        import torch
        from PIL import Image  # type: ignore[import-untyped]

        tensors = []
        valid_flags: list[bool] = []
        for p in image_paths:
            if p.exists():
                try:
                    img = Image.open(p).convert("RGB")
                    tensors.append(self._preprocess(img))
                    valid_flags.append(True)
                    continue
                except Exception:
                    print(f"[image-embed] WARNING: failed to load {p}, using zeros.", file=sys.stderr)
            tensors.append(torch.zeros(3, 224, 224))
            valid_flags.append(False)

        batch = torch.stack(tensors).to(self._device)
        with torch.no_grad():
            features = self._model.encode_image(batch)
        vecs = features.cpu().numpy().astype(np.float32)

        # L2-normalise valid rows; zero out invalid
        results: list[list[float]] = []
        for i, valid in enumerate(valid_flags):
            v = vecs[i]
            if valid:
                norm = float(np.linalg.norm(v))
                if norm > 1e-9:
                    v = v / norm
            else:
                v = np.zeros(_IMAGE_DIM, dtype=np.float32)
            results.append(v.tolist())
        return results


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


# ---------------------------------------------------------------------------
# Per-file embedding
# ---------------------------------------------------------------------------


def embed_file(
    input_path: Path,
    output_path: Path,
    encoder: _ImageEncoder,
    data_root: Path,
    *,
    batch_size: int,
    dry_run: bool,
) -> dict[str, Any]:
    rows = _read_jsonl(input_path)
    if dry_run:
        rows = rows[:_DRY_RUN_LIMIT]

    image_paths = [data_root / str(row.get("url", "")) for row in rows]

    missing = sum(1 for p in image_paths if not p.exists())
    if missing:
        print(
            f"[image-embed]   {missing}/{len(rows)} image files missing on disk.",
            file=sys.stderr,
        )

    t0 = time.perf_counter()
    all_embeddings: list[list[float]] = []
    for start in range(0, len(rows), batch_size):
        batch = image_paths[start : start + batch_size]
        all_embeddings.extend(encoder.encode_batch(batch))
        done = min(start + batch_size, len(rows))
        print(f"\r[image-embed]   {done}/{len(rows)} rows encoded", end="", file=sys.stderr)
    print(file=sys.stderr)
    elapsed = time.perf_counter() - t0

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for row, emb in zip(rows, all_embeddings):
                enriched = dict(row)
                enriched["image_embedding"] = emb
                fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    return {
        "input": str(input_path),
        "output": str(output_path) if not dry_run else "(dry-run, not written)",
        "rows": len(rows),
        "missing_images": missing,
        "embedding_dim": _IMAGE_DIM,
        "elapsed_sec": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-compute BiomedCLIP image embeddings for dataset annotation JSONL files."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        metavar="JSONL",
        default=None,
        help=(
            "One or more annotation JSONL files to embed. "
            f"Default: {', '.join(_DEFAULT_INPUTS)}"
        ),
    )
    parser.add_argument(
        "--data-root",
        default=_DEFAULT_DATA_ROOT,
        help=f"Root directory that image url paths are relative to (default: {_DEFAULT_DATA_ROOT})",
    )
    parser.add_argument(
        "--output-dir",
        default=_DEFAULT_OUTPUT_DIR,
        help=f"Directory to write enriched JSONL files (default: {_DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=_DEFAULT_BATCH_SIZE,
        help=f"Image encoding batch size (default: {_DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=f"Encode only the first {_DRY_RUN_LIMIT} rows per file; do not write output",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    input_paths = [_resolve(p) for p in (args.input or _DEFAULT_INPUTS)]
    data_root = _resolve(args.data_root)
    output_dir = _resolve(args.output_dir)

    missing_inputs = [p for p in input_paths if not p.exists()]
    if missing_inputs:
        for p in missing_inputs:
            print(f"[image-embed] ERROR: input file not found: {p}", file=sys.stderr)
        sys.exit(1)

    encoder = _ImageEncoder()
    encoder.load()

    all_stats: list[dict[str, Any]] = []
    total_start = time.perf_counter()

    for input_path in input_paths:
        stem = input_path.stem  # e.g. "cholect50_chunks"
        output_path = output_dir / f"{stem}_image_embedded.jsonl"
        print(f"\n[image-embed] {input_path.name} → {output_path.name}", file=sys.stderr)

        file_stats = embed_file(
            input_path,
            output_path,
            encoder,
            data_root,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
        )
        all_stats.append(file_stats)
        print(
            f"[image-embed]   {file_stats['rows']} rows | "
            f"dim={file_stats['embedding_dim']} | "
            f"{file_stats['elapsed_sec']}s",
            file=sys.stderr,
        )

    total_elapsed = round(time.perf_counter() - total_start, 2)
    summary: dict[str, Any] = {
        "model": _ImageEncoder.MODEL_TAG,
        "data_root": str(data_root),
        "batch_size": args.batch_size,
        "dry_run": args.dry_run,
        "total_elapsed_sec": total_elapsed,
        "files": all_stats,
    }

    if not args.dry_run:
        stats_path = output_dir / "image_embed_stats.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with stats_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        print(f"\n[image-embed] Stats written to {stats_path}", file=sys.stderr)
    else:
        print("\n[image-embed] Dry-run summary:", file=sys.stderr)
        print(json.dumps(summary, indent=2), file=sys.stderr)

    total_rows = sum(s["rows"] for s in all_stats)
    print(f"[image-embed] Done. {total_rows} rows in {total_elapsed}s.", file=sys.stderr)


def main() -> None:
    print(
        "WARNING: embed_image_chunks.py is deprecated.\n"
        "Use embed_chunks.py --modality image --source-type case instead.",
        file=sys.stderr,
    )
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
