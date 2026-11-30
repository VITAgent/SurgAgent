"""Fetch Vanderbilt Open Manual PDFs/texts from the open-source RAG repo.

The upstream repository keeps the Vanderbilt Open Manual of Surgery documents
under ``vumc_pdfs/`` and extracted text under ``pdf_texts/``.  This script
materializes those source artifacts into the staging layout consumed by
``scripts/parse_all_guidelines.py`` (under the KB source-data root, i.e.
``surgagent/knowledge_base/data/source_data`` or ``$SURGAGENT_KB_SOURCE_DATA``):

    <source_data_root>/_open_manual_surgery_source/
      <entry_id>/
        content.pdf
        source_text.txt
        article_record.json

Run the MinerU parse after fetching:

    export MINERU_SERVER_URL=http://localhost:8888
    python scripts/parse_all_guidelines.py --sources open_manual_surgery --output-suffix _hybrid
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote
from urllib.request import Request, urlopen

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from surgagent.knowledge_base.ingest._paths import SOURCE_DATA_ROOT  # noqa: E402

DEFAULT_OUTPUT_ROOT = SOURCE_DATA_ROOT / "_open_manual_surgery_source"
UPSTREAM_REPO = "MiningMyBusiness/surgical-information-assistant"
UPSTREAM_REPO_URL = f"https://github.com/{UPSTREAM_REPO}"
GITHUB_API_ROOT = f"https://api.github.com/repos/{UPSTREAM_REPO}/contents"
RAW_BASE = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/main"
SOURCE_ID = "open_manual_surgery"
SOURCE_FAMILY = "open_manual"
SOURCE_COLLECTION = (
    "Vanderbilt University Open Manual of Surgery in Resource-Limited Settings"
)
LICENSE = "CC BY-NC 3.0 / VUMC Open Manual reuse terms"
LICENSE_URL = "https://www.vumc.org/global-surgical-atlas/assessment"
LICENSE_NOTE = (
    "Reuse and modification are allowed for non-commercial, freely available "
    "derived work; preserve Vanderbilt/Open Manual attribution."
)
ATTRIBUTION = (
    "Vanderbilt University Medical Center, Open Manual of Surgery in "
    "Resource-Limited Settings"
)


def _get_json(url: str) -> Any:
    request = Request(url, headers={"Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _download(url: str, path: Path, *, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "SurgAgentGym-KB-fetcher"})
    with urlopen(request, timeout=180) as response:
        path.write_bytes(response.read())
    return True


def _slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"\([^)]*\)", "", value)
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-{2,}", "-", value).strip("-")
    return value[:96] or "open-manual-document"


def _title_from_name(name: str) -> str:
    decoded = unquote(name)
    title = Path(decoded).stem.strip()
    title = re.sub(r"\s+", " ", title)
    return title


def _api_items(path: str) -> list[dict[str, Any]]:
    data = _get_json(f"{GITHUB_API_ROOT}/{path}?ref=main")
    if not isinstance(data, list):
        raise RuntimeError(f"Expected a directory listing for {path!r}")
    return [item for item in data if isinstance(item, dict)]


def _raw_url(path: str, name: str) -> str:
    return f"{RAW_BASE}/{path}/{name}"


def fetch_open_manual(
    *,
    output_root: Path,
    limit: int | None = None,
    force: bool = False,
    sleep_sec: float = 0.0,
) -> dict[str, Any]:
    pdf_items = [item for item in _api_items("vumc_pdfs") if item.get("name", "").endswith(".pdf")]
    text_items = {
        str(item.get("name")): item
        for item in _api_items("pdf_texts")
        if str(item.get("name", "")).endswith(".txt")
    }

    if limit is not None:
        pdf_items = pdf_items[:limit]

    output_root.mkdir(parents=True, exist_ok=True)
    accessed_at = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    used_entry_ids: set[str] = set()

    for idx, pdf_item in enumerate(pdf_items, start=1):
        pdf_name = str(pdf_item["name"])
        title = _title_from_name(pdf_name)
        entry_id = _slugify(title)
        if entry_id in used_entry_ids:
            entry_id = f"{entry_id}-{idx:03d}"
        used_entry_ids.add(entry_id)

        text_name = f"{Path(pdf_name).stem}.txt"
        text_item = text_items.get(text_name)
        entry_dir = output_root / entry_id
        pdf_url = str(pdf_item.get("download_url") or _raw_url("vumc_pdfs", pdf_name))
        text_url = (
            str(text_item.get("download_url"))
            if text_item and text_item.get("download_url")
            else _raw_url("pdf_texts", text_name)
        )

        print(f"[{idx}/{len(pdf_items)}] {entry_id}")
        pdf_downloaded = _download(pdf_url, entry_dir / "content.pdf", force=force)
        text_downloaded = False
        if text_item is not None:
            text_downloaded = _download(text_url, entry_dir / "source_text.txt", force=force)

        record = {
            "entry_id": entry_id,
            "source_id": SOURCE_ID,
            "source_family": SOURCE_FAMILY,
            "title": title,
            "document_type": "Open Manual of Surgery",
            "procedure": [],
            "year": None,
            "license": LICENSE,
            "license_url": LICENSE_URL,
            "license_note": LICENSE_NOTE,
            "attribution": ATTRIBUTION,
            "source_collection": SOURCE_COLLECTION,
            "source_url": pdf_url,
            "text_source_url": text_url if text_item is not None else None,
            "upstream_repo": UPSTREAM_REPO_URL,
            "upstream_path": f"vumc_pdfs/{pdf_name}",
            "upstream_text_path": f"pdf_texts/{text_name}" if text_item is not None else None,
            "original_filename": unquote(pdf_name),
            "accessed_at": accessed_at,
        }
        (entry_dir / "article_record.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        records.append(
            {
                "entry_id": entry_id,
                "title": title,
                "pdf_downloaded": pdf_downloaded,
                "text_downloaded": text_downloaded,
                "has_text_sidecar": text_item is not None,
            }
        )
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    manifest = {
        "created_at": accessed_at,
        "source_id": SOURCE_ID,
        "source_family": SOURCE_FAMILY,
        "source_collection": SOURCE_COLLECTION,
        "upstream_repo": UPSTREAM_REPO_URL,
        "output_root": str(output_root),
        "num_documents": len(records),
        "records": records,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Vanderbilt Open Manual source PDFs/texts for MinerU parsing."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Staging directory (default: %(default)s).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test limit.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=0.0,
        help="Optional delay between documents to be polite to GitHub raw.",
    )
    args = parser.parse_args()

    try:
        manifest = fetch_open_manual(
            output_root=args.output_root,
            limit=args.limit,
            force=args.force,
            sleep_sec=args.sleep_sec,
        )
    except (HTTPError, URLError, TimeoutError) as exc:
        print(f"Fetch failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        "Fetched "
        f"{manifest['num_documents']} Open Manual documents to {manifest['output_root']}"
    )


if __name__ == "__main__":
    main()
