"""Batch-parse KB source PDFs via MinerU and save results to external drive.

Covers: SAGES, TG18, WSES guidelines, textbooks, Vanderbilt Open Manual
documents, and StatPearls articles.

Usage
-----
    export MINERU_SERVER_URL=http://localhost:8888
    python scripts/parse_all_guidelines.py

    # StatPearls only:
    python scripts/parse_all_guidelines.py --sources statpearls

    # Vanderbilt Open Manual only:
    python scripts/parse_all_guidelines.py --sources open_manual_surgery --output-suffix _hybrid

Output structure on the target drive
-------------------------------------
    <output_root>/
      sages_guidelines/
        <guideline_id>/
          content.pdf            -- copy of original PDF
          article_record.json   -- copy of metadata
          parsed_elements.json  -- list of parsed elements (JSON)
          content_mineru.md     -- full document markdown
          figures/              -- extracted figure images
          tables/               -- extracted table images
      tg18_guidelines/ ...
      wses_guidelines/ ...
      open_manual_surgery_hybrid/
        <entry_id>/
          content.pdf
          article_record.json
          parsed_elements.json
          content_mineru.md
          figures/
          tables/
      statpearls/
        <nbk_id>_<slug>/
          content.pdf            -- copy of browser-rendered PDF
          article_record.json   -- copy of metadata
          parsed_elements.json
          content_mineru.md
          figures/
          tables/

Already-processed guidelines are skipped (parsed_elements.json exists).
Re-run any time to pick up new or failed ones.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

# Ensure the project root (parent of scripts/) is on sys.path so that
# "surgagent" can be imported when running this script directly.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from surgagent.knowledge_base.ingest._paths import SSD_DATA_ROOT  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

KB_SOURCES = Path("kb_source_collection/kb_pipeline/sources")

# Standard guideline collections (PDF at <dir>/content.pdf).
# "books" follows the same on-disk shape (one subdir per book, content.pdf
# at the root) so the same routing handles it; the only thing that changes
# is the output destination directory below.
GUIDELINE_SOURCES = [
    "sages_guidelines",
    "tg18_guidelines",
    "wses_guidelines",
    "books",
]

# Parsed-source staging root (shared with the ingest pipeline; set
# SURGAGENT_SSD_DATA_ROOT to place it on external storage).
OUTPUT_ROOT = SSD_DATA_ROOT

# StatPearls: staged under <OUTPUT_ROOT>/_statpearls_source/<entry>/;
# the PDF is at <dir>/source/NBK*.browser-rendered.pdf
STATPEARLS_SOURCE = OUTPUT_ROOT / "_statpearls_source"
OPEN_MANUAL_SOURCE = OUTPUT_ROOT / "_open_manual_surgery_source"

MINERU_URL = os.environ.get("MINERU_SERVER_URL", "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_all_guidelines(sources: list[str] | None = None) -> list[tuple[str, Path]]:
    """Return list of (source_name, article_dir) for every parseable PDF found.

    sources: if given, limit to these source names (e.g. ["statpearls"])
    """
    result = []

    # Standard guideline sources (PDF at <dir>/content.pdf)
    for source_name in GUIDELINE_SOURCES:
        if sources and source_name not in sources:
            continue
        source_dir = KB_SOURCES / source_name
        if not source_dir.exists():
            log.warning("Source directory not found, skipping: %s", source_dir)
            continue
        for pdf_path in sorted(source_dir.glob("*/content.pdf")):
            result.append((source_name, pdf_path.parent))

    # StatPearls (PDF at <dir>/source/NBK*.browser-rendered.pdf)
    if not sources or "statpearls" in sources:
        if not STATPEARLS_SOURCE.exists():
            log.warning("StatPearls source not found, skipping: %s", STATPEARLS_SOURCE)
        else:
            for article_dir in sorted(STATPEARLS_SOURCE.glob("nbk*")):
                if article_dir.is_dir():
                    result.append(("statpearls", article_dir))

    if not sources or "open_manual_surgery" in sources:
        if not OPEN_MANUAL_SOURCE.exists():
            log.warning("Open Manual source not found, skipping: %s", OPEN_MANUAL_SOURCE)
        else:
            for article_dir in sorted(OPEN_MANUAL_SOURCE.iterdir()):
                if article_dir.is_dir() and (article_dir / "content.pdf").exists():
                    result.append(("open_manual_surgery", article_dir))

    return result


def _find_pdf(article_dir: Path, source_name: str) -> Path | None:
    """Return the PDF path for a given article directory and source type."""
    if source_name == "statpearls":
        # StatPearls: browser-rendered PDF in source/ subdir
        candidates = sorted(article_dir.glob("source/*.pdf"))
        return candidates[0] if candidates else None
    else:
        # Standard guidelines: content.pdf at root
        p = article_dir / "content.pdf"
        return p if p.exists() else None


def _serialize_elements(elements: list) -> list[dict]:
    """Convert list[ParsedElement] to JSON-serializable list of dicts."""
    return [dataclasses.asdict(el) for el in elements]


def _process_one(article_dir: Path, output_dir: Path, source_name: str) -> bool:
    """Parse one article and write results to output_dir.

    Returns True on success, False on failure.
    """
    done_marker = output_dir / "parsed_elements.json"
    if done_marker.exists():
        log.info("SKIP  %s  (already done)", article_dir.name)
        return True

    pdf_path = _find_pdf(article_dir, source_name)
    if pdf_path is None:
        log.error("FAIL  %s: no PDF found", article_dir.name)
        return False

    meta_path = article_dir / "article_record.json"

    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("START %s", article_dir.name)
    t0 = time.monotonic()

    try:
        from surgagent.knowledge_base.ingest.parse_pdf import parse_document  # noqa: PLC0415

        elements = parse_document(pdf_path, output_dir=output_dir)

    except Exception as exc:
        log.error("FAIL  %s: %s", article_dir.name, exc)
        # Write an error marker so we can inspect failures
        (output_dir / "parse_error.txt").write_text(str(exc))
        return False

    elapsed = time.monotonic() - t0

    # Write parsed elements
    done_marker.write_text(
        json.dumps(_serialize_elements(elements), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Copy original PDF
    dest_pdf = output_dir / "content.pdf"
    if not dest_pdf.exists():
        shutil.copy2(pdf_path, dest_pdf)

    # Copy metadata
    if meta_path.exists():
        dest_meta = output_dir / "article_record.json"
        if not dest_meta.exists():
            shutil.copy2(meta_path, dest_meta)

    by_type: dict[str, int] = {}
    for el in elements:
        by_type[el.element_type] = by_type.get(el.element_type, 0) + 1

    log.info(
        "DONE  %s  (%d elements, %.1fs)  %s",
        article_dir.name, len(elements), elapsed,
        " ".join(f"{t}:{n}" for t, n in sorted(by_type.items())),
    )
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(description="Batch-parse guideline PDFs via MinerU.")
    ap.add_argument(
        "--sources", nargs="+",
        help="Limit to specific sources, e.g. --sources statpearls sages_guidelines",
    )
    ap.add_argument(
        "--output-suffix", default="",
        help="Suffix appended to each source output dir, e.g. --output-suffix _hybrid",
    )
    ap.add_argument(
        "--shard", default=None,
        help="Pick a subset by index modulo: '0/4' takes every 4th entry "
             "starting at offset 0. Used to split work across parallel parsers.",
    )
    args = ap.parse_args()

    if not MINERU_URL:
        log.error(
            "MINERU_SERVER_URL is not set.\n"
            "  export MINERU_SERVER_URL=http://localhost:8888"
        )
        sys.exit(1)

    if not OUTPUT_ROOT.parent.exists():
        log.error("Parsed-source root parent does not exist: %s (set SURGAGENT_SSD_DATA_ROOT)", OUTPUT_ROOT)
        sys.exit(1)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    suffix = args.output_suffix
    articles = _find_all_guidelines(sources=args.sources)
    if args.shard:
        try:
            offset_str, modulo_str = args.shard.split("/")
            offset = int(offset_str)
            modulo = int(modulo_str)
            assert 0 <= offset < modulo
        except (ValueError, AssertionError):
            log.error("--shard must be 'offset/modulo' with 0 <= offset < modulo")
            sys.exit(1)
        before = len(articles)
        articles = [a for i, a in enumerate(articles) if i % modulo == offset]
        log.info("Shard %d/%d: %d -> %d entries", offset, modulo, before, len(articles))
    log.info("Found %d PDFs to process", len(articles))
    log.info("Output root: %s", OUTPUT_ROOT)
    if suffix:
        log.info("Output suffix: %s", suffix)

    results = {"ok": 0, "skip": 0, "fail": 0}

    for i, (source_name, article_dir) in enumerate(articles, 1):
        output_dir = OUTPUT_ROOT / (source_name + suffix) / article_dir.name
        done_marker = output_dir / "parsed_elements.json"

        log.info("[%d/%d] %s/%s", i, len(articles), source_name, article_dir.name)

        if done_marker.exists():
            results["skip"] += 1
            log.info("SKIP  (already done)")
            continue

        ok = _process_one(article_dir, output_dir, source_name)
        if ok:
            results["ok"] += 1
        else:
            results["fail"] += 1

    log.info(
        "Finished: %d parsed, %d skipped, %d failed  (total %d)",
        results["ok"], results["skip"], results["fail"], len(articles),
    )

    if results["fail"]:
        log.warning(
            "%d guidelines failed. Check parse_error.txt files in output directories.",
            results["fail"],
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
