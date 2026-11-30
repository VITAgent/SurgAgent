"""MinerU server client -- Stage 1 PDF parsing via remote MinerU instance (v3 API).

Drop-in replacement for local Docling parsing.  Sends a PDF to a running
MinerU FastAPI server (>= 3.0) and converts the structured output to
list[ParsedElement].

Usage
-----
Set the environment variable before running the pipeline:

    export MINERU_SERVER_URL=http://localhost:8888

parse_document() in parse_pdf.py automatically routes to this client when
MINERU_SERVER_URL is set.

Direct usage:
    from surgagent.knowledge_base.ingest.mineru_client import parse_via_mineru_server
    elements = parse_via_mineru_server(Path("guideline.pdf"), output_dir=Path("out"))

Optional env vars
-----------------
MINERU_SERVER_URL   Base URL of the MinerU server (required to activate routing)
MINERU_BACKEND      Backend sent per-request to the server.
                    Default: hybrid-auto-engine (matches the slurm server
                    default; cleaner OCR + heading detection at the cost
                    of ~2x parse time vs pipeline).
                    Options: pipeline | vlm-auto-engine | hybrid-auto-engine
MINERU_TIMEOUT      HTTP timeout in seconds for individual requests (default: 30)
MINERU_POLL_TIMEOUT Total seconds to wait for a task to complete (default: 600)

MinerU v3 API flow
------------------
1. POST /tasks  -- submit PDF, receive task_id (202)
2. GET  /tasks/{task_id}  -- poll until status == "completed" or "failed"
3. GET  /tasks/{task_id}/result  -- download ZIP with content_list + images

MinerU content_list entry types
--------------------------------
text        plain paragraph; headings encoded as "# Title", "## Sub", etc.
table       HTML table in .text field; img_path for visual crop
image       figure; img_path for extracted image
equation    LaTeX math block
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

# Per-request HTTP timeout (health check / status poll / result download).
_HTTP_TIMEOUT = int(os.getenv("MINERU_TIMEOUT", "30"))

# Maximum time to wait for a single PDF to be parsed (seconds).
_POLL_TIMEOUT = int(os.getenv("MINERU_POLL_TIMEOUT", "600"))

# Backend sent with every parse request.  "pipeline" is the safest choice:
# it works on CPU-only servers without torch being installed locally on the
# server and produces good quality output for English surgical guidelines.
_BACKEND = os.getenv("MINERU_BACKEND", "hybrid-auto-engine")

# Regex to detect markdown headings emitted by MinerU (# ... through ######)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)")

# MinerU list-item prefixes
_LIST_RE = re.compile(r"^(\s*[-*+]|\s*\d+[.)]) ")

# Multipart boundary constant
_BOUNDARY = "----SurgAgentGymBoundary"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def parse_via_mineru_server(
    pdf_path: str | Path,
    output_dir: str | Path | None = None,
    server_url: str | None = None,
) -> list[Any]:  # list[ParsedElement] -- import deferred to avoid circular
    """Parse a guideline PDF via the remote MinerU server (v3 async API).

    Parameters
    ----------
    pdf_path   : path to the content.pdf to parse
    output_dir : optional directory for extracted images (figures/ and tables/)
    server_url : override MINERU_SERVER_URL env var (useful for testing)

    Returns
    -------
    list[ParsedElement] in document order

    Raises
    ------
    RuntimeError  if the server is unreachable or returns an error
    FileNotFoundError  if pdf_path does not exist
    """
    # Import here to avoid circular dependency (parse_pdf imports us)
    from surgagent.knowledge_base.ingest.parse_pdf import (  # noqa: PLC0415
        ParsedElement,
        _build_table_plain_text,
        _extract_figure_context,
        _is_noise_heading,
        _normalize_text,
    )

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    url = (server_url or os.environ.get("MINERU_SERVER_URL", "")).rstrip("/")
    if not url:
        raise RuntimeError(
            "MINERU_SERVER_URL is not set.\n"
            "  Start scripts/start_mineru_server.py on a GPU host and, if it is remote,\n"
            "  forward its port, e.g.  ssh -L 8888:localhost:8888 <user>@<gpu-host>\n"
            "  Then:  export MINERU_SERVER_URL=http://localhost:8888"
        )

    _check_server_health(url)

    _log.info(
        "Submitting %s to MinerU server at %s (backend=%s)",
        pdf_path.name, url, _BACKEND,
    )

    # 1. Submit task
    task_id = _submit_task(url, pdf_path)
    _log.info("Task submitted: %s", task_id)

    # 2. Poll until done
    _poll_until_done(url, task_id)

    # 3. Download ZIP result
    zip_bytes = _download_result(url, task_id)

    # 4. Unpack ZIP
    out_dir = Path(output_dir) if output_dir else None
    content_list, images, markdown = _unpack_zip(zip_bytes)

    # 4b. Save markdown alongside the PDF (useful as human-readable preview)
    if markdown and out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "content_mineru.md").write_text(markdown, encoding="utf-8")
        _log.debug("Saved markdown: %s", out_dir / "content_mineru.md")

    # 5. Convert to ParsedElement objects (also saves images to tables/ or figures/)
    elements = _content_list_to_elements(
        content_list=content_list,
        images=images,
        output_dir=out_dir,
        parsed_element_cls=ParsedElement,
        is_noise_heading=_is_noise_heading,
        normalize_text=_normalize_text,
        build_plain_text=_build_table_plain_text,
    )

    # 6. Second pass: fill context_before / context_after for tables and figures
    for idx, el in enumerate(elements):
        if el.element_type in {"figure", "table"}:
            before, after = _extract_figure_context(elements, idx)
            el.context_before = before
            el.context_after = after

    _log.info("MinerU parsed %d elements from %s", len(elements), pdf_path.name)
    return elements


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _check_server_health(url: str) -> None:
    """Raise RuntimeError if the server health endpoint is not reachable."""
    health_url = f"{url}/health"
    try:
        with urllib.request.urlopen(health_url, timeout=_HTTP_TIMEOUT) as resp:
            if resp.status != 200:
                raise RuntimeError(
                    f"MinerU server at {url} returned status {resp.status} on /health"
                )
            info = json.loads(resp.read())
            _log.debug("Server health: %s", info)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"MinerU server is not reachable at {url}.\n"
            f"  Is the server running and its port forwarded?  "
            f"ssh -L 8888:localhost:8888 <user>@<gpu-host>\n"
            f"  Error: {exc}"
        ) from exc


def _multipart_field(name: str, value: str) -> bytes:
    return (
        f"--{_BOUNDARY}\r\n"
        f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
        f"{value}\r\n"
    ).encode()


def _submit_task(url: str, pdf_path: Path) -> str:
    """POST the PDF to /tasks and return the task_id string."""
    endpoint = f"{url}/tasks"
    pdf_bytes = pdf_path.read_bytes()

    body = (
        _multipart_field("backend", _BACKEND)
        + _multipart_field("lang_list", "en")
        + _multipart_field("parse_method", "auto")
        + _multipart_field("return_content_list", "true")
        + _multipart_field("return_images", "true")
        + _multipart_field("return_md", "true")
        + _multipart_field("response_format_zip", "true")
        + (
            f"--{_BOUNDARY}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{pdf_path.name}"\r\n'
            f"Content-Type: application/pdf\r\n\r\n"
        ).encode()
        + pdf_bytes
        + f"\r\n--{_BOUNDARY}--\r\n".encode()
    )

    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={_BOUNDARY}"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read())
            _log.debug("Task submit response: %s", data)
            task_id = data.get("task_id") or data.get("id")
            if not task_id:
                raise RuntimeError(
                    f"MinerU /tasks response missing task_id: {data}"
                )
            return task_id
    except urllib.error.HTTPError as exc:
        body_preview = exc.read(500).decode(errors="replace")
        raise RuntimeError(
            f"MinerU /tasks returned HTTP {exc.code} for {pdf_path.name}.\n"
            f"  Response: {body_preview}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Connection error submitting {pdf_path.name}: {exc}"
        ) from exc


def _poll_until_done(url: str, task_id: str) -> None:
    """Poll GET /tasks/{task_id} until status is completed or failed."""
    status_url = f"{url}/tasks/{task_id}"
    deadline = time.monotonic() + _POLL_TIMEOUT
    interval = 2.0  # start polling every 2 s

    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(status_url, timeout=_HTTP_TIMEOUT) as resp:
                data = json.loads(resp.read())
        except urllib.error.URLError as exc:
            _log.warning("Poll request failed (will retry): %s", exc)
            time.sleep(interval)
            continue

        status = data.get("status", "")
        _log.debug("Task %s status: %s", task_id, status)

        if status == "completed":
            _log.info("Task %s completed.", task_id)
            return
        if status == "failed":
            error = data.get("error", "unknown error")
            raise RuntimeError(
                f"MinerU task {task_id} failed: {error}"
            )

        # Still pending / processing -- back off slightly, max 10 s
        time.sleep(interval)
        interval = min(interval * 1.5, 10.0)

    raise RuntimeError(
        f"MinerU task {task_id} did not complete within {_POLL_TIMEOUT}s"
    )


def _download_result(url: str, task_id: str) -> bytes:
    """GET /tasks/{task_id}/result and return raw ZIP bytes."""
    result_url = f"{url}/tasks/{task_id}/result"
    try:
        with urllib.request.urlopen(result_url, timeout=_HTTP_TIMEOUT) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body_preview = exc.read(500).decode(errors="replace")
        raise RuntimeError(
            f"MinerU /tasks/{task_id}/result returned HTTP {exc.code}.\n"
            f"  Response: {body_preview}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Connection error downloading result for task {task_id}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# ZIP unpacking
# ---------------------------------------------------------------------------

def _unpack_zip(
    zip_bytes: bytes,
) -> tuple[list[dict], dict[str, bytes], str | None]:
    """Extract content_list, images, and markdown from the MinerU ZIP response.

    Images are returned as raw bytes and NOT saved to disk here -- saving is
    done later in _content_list_to_elements so each image lands in the correct
    subdirectory (tables/ vs figures/) based on its element type.

    Returns
    -------
    content_list  : list of MinerU content items (v1 flat format)
    images        : dict mapping ZIP image path -> raw image bytes
    markdown      : full document markdown string, or None if not present
    """
    content_list: list[dict] = []
    images: dict[str, bytes] = {}
    markdown: str | None = None

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        _log.debug("ZIP contains: %s", names)

        # content_list: prefer v1 (flat, page_idx per item) over v2 (nested pages)
        cl_candidates = [
            n for n in names if n.endswith("_content_list.json") and "v2" not in n
        ] or [n for n in names if n.endswith("_content_list_v2.json")]

        if cl_candidates:
            raw = zf.read(cl_candidates[0])
            content_list = json.loads(raw)
            _log.debug(
                "Loaded content_list from %s (%d items)",
                cl_candidates[0], len(content_list),
            )
        else:
            _log.warning("No content_list.json found in MinerU ZIP response")

        # Markdown file (present when return_md=true)
        md_candidates = [n for n in names if n.endswith(".md")]
        if md_candidates:
            markdown = zf.read(md_candidates[0]).decode("utf-8", errors="replace")
            _log.debug("Loaded markdown from %s (%d chars)", md_candidates[0], len(markdown))

        # Collect all image files as raw bytes (saving happens in _content_list_to_elements)
        for name in names:
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                images[name] = zf.read(name)

    return content_list, images, markdown


# ---------------------------------------------------------------------------
# Content list -> ParsedElement conversion
# ---------------------------------------------------------------------------

def _content_list_to_elements(
    content_list: list[dict],
    images: dict[str, bytes],
    output_dir: Path | None,
    parsed_element_cls: type,
    is_noise_heading: Any,
    normalize_text: Any,
    build_plain_text: Any,
) -> list[Any]:
    """Convert MinerU content_list entries to ParsedElement objects."""
    elements = []
    table_counter = 0
    figure_counter = 0

    for item in content_list:
        item_type = item.get("type", "")
        raw_text = item.get("text", "") or ""
        page_num = int(item.get("page_idx", 0)) + 1  # MinerU is 0-based

        # ------------------------------------------------------------------
        # HEADING  (type="header"  OR  type="text" with text_level field)
        # MinerU v1: headings are NOT prefixed with "# " -- they use either
        # type="header" or a "text_level" integer on a text item.
        # ------------------------------------------------------------------
        text_level = item.get("text_level")
        is_header = item_type == "header" or (
            item_type == "text" and text_level is not None
        )

        if is_header:
            heading_text = normalize_text(raw_text)
            if not heading_text or is_noise_heading(heading_text):
                continue
            level = min(int(text_level or 1), 3)
            elements.append(parsed_element_cls(
                element_type="heading",
                text=heading_text,
                heading_level=level,
                page_num=page_num,
            ))

        # ------------------------------------------------------------------
        # TEXT / LIST
        # ------------------------------------------------------------------
        elif item_type in ("text", "title", ""):
            text = normalize_text(raw_text)
            if not text:
                continue

            # MinerU sometimes emits markdown-prefixed headings in text fields
            heading_match = _HEADING_RE.match(text)
            if heading_match:
                level = min(len(heading_match.group(1)), 3)
                heading_text = heading_match.group(2).strip()
                if is_noise_heading(heading_text):
                    continue
                elements.append(parsed_element_cls(
                    element_type="heading",
                    text=heading_text,
                    heading_level=level,
                    page_num=page_num,
                ))
            elif _LIST_RE.match(text):
                elements.append(parsed_element_cls(
                    element_type="list",
                    text=text,
                    page_num=page_num,
                ))
            else:
                elements.append(parsed_element_cls(
                    element_type="text",
                    text=text,
                    page_num=page_num,
                ))

        # ------------------------------------------------------------------
        # LIST items
        # ------------------------------------------------------------------
        elif item_type == "list":
            text = normalize_text(raw_text)
            if text:
                elements.append(parsed_element_cls(
                    element_type="list",
                    text=text,
                    page_num=page_num,
                ))

        # ------------------------------------------------------------------
        # TABLE
        # MinerU v1 stores HTML in "table_body", not "text"
        # ------------------------------------------------------------------
        elif item_type == "table":
            table_counter += 1
            table_html = (
                item.get("table_body") or raw_text
            ).strip() or None

            table_md = _html_table_to_markdown(table_html) if table_html else None

            raw_captions = item.get("table_caption") or item.get("caption") or []
            caption = normalize_text(" ".join(raw_captions)) if raw_captions else None

            image_path_str = _save_and_resolve_image(
                item.get("img_path"), images, output_dir, "tables", table_counter
            )

            status = "mineru_text" if (table_md and table_md.strip()) else "image_backed_only"
            retrieval_text = build_plain_text(table_md, caption)

            elements.append(parsed_element_cls(
                element_type="table",
                text=retrieval_text,
                table_markdown=table_md,
                table_html=table_html,
                caption=caption,
                image_path=image_path_str,
                table_extraction_status=status,
                table_extraction_confidence=None,
                page_num=page_num,
            ))

        # ------------------------------------------------------------------
        # FIGURE / IMAGE
        # ------------------------------------------------------------------
        elif item_type in ("image", "figure", "image_body"):
            figure_counter += 1
            raw_captions = (
                item.get("image_caption")
                or item.get("img_caption")
                or item.get("figure_caption")
                or item.get("caption")
                or []
            )
            caption = normalize_text(" ".join(raw_captions)) if raw_captions else None

            image_path_str = _save_and_resolve_image(
                item.get("img_path"), images, output_dir, "figures", figure_counter
            )

            elements.append(parsed_element_cls(
                element_type="figure",
                text=caption or "",
                caption=caption,
                image_path=image_path_str,
                page_num=page_num,
            ))

        # ------------------------------------------------------------------
        # EQUATION / FORMULA
        # ------------------------------------------------------------------
        elif item_type in ("equation", "interline_equation", "inline_equation"):
            text = normalize_text(raw_text)
            if text:
                elements.append(parsed_element_cls(
                    element_type="formula",
                    text=text,
                    page_num=page_num,
                ))

        else:
            text = normalize_text(raw_text)
            if text:
                elements.append(parsed_element_cls(
                    element_type="text",
                    text=text,
                    page_num=page_num,
                ))

    return elements


# ---------------------------------------------------------------------------
# HTML table -> GFM markdown converter
# ---------------------------------------------------------------------------

_TD_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_tags(html: str) -> str:
    return (
        _TAG_RE.sub("", html)
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
        .strip()
    )


def _html_table_to_markdown(html: str | None) -> str | None:
    """Convert a simple HTML table to GitHub-flavored markdown."""
    if not html:
        return None

    rows_raw = _TR_RE.findall(html)
    if not rows_raw:
        return None

    rows: list[list[str]] = []
    for row_html in rows_raw:
        cells = [_strip_tags(c) for c in _TD_RE.findall(row_html)]
        if any(cells):
            rows.append(cells)

    if not rows:
        return None

    width = max(len(r) for r in rows)
    if width == 0:
        return None

    padded = [r + [""] * (width - len(r)) for r in rows]

    if not any(any(c for c in row) for row in padded):
        return None

    header = padded[0]
    body = padded[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Image saving + path resolution
# ---------------------------------------------------------------------------

def _save_and_resolve_image(
    raw_path: str | None,
    images: dict[str, bytes],
    output_dir: Path | None,
    subdir: str,
    counter: int,
) -> str | None:
    """Save the image to output_dir/<subdir>/ and return its absolute path.

    MinerU stores images with hash-based names (e.g. "images/a3f4b2...jpg"),
    so we cannot infer type from the filename.  Instead we call this function
    with the correct subdir ("tables" or "figures") based on the element type
    we are currently processing.
    """
    if output_dir is None:
        return None

    dest_dir = output_dir / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)

    if raw_path:
        # raw_path is relative inside the ZIP (e.g. "images/<hash>.jpg")
        # Look it up by basename to handle path prefix differences
        fname = Path(raw_path).name
        img_bytes = images.get(raw_path) or next(
            (v for k, v in images.items() if Path(k).name == fname), None
        )
        if img_bytes:
            dest = dest_dir / fname
            if not dest.exists():
                dest.write_bytes(img_bytes)
            _log.debug("Saved image: %s", dest)
            return str(dest)

    return None
