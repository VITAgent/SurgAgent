"""Web content extraction for the web_search tool (issue #136).

After a search returns result URLs, the extraction step opens the top pages
and returns content the agent can actually use — beyond the snippet. Three
depths, chosen by the agent via web_search's ``mode`` parameter:

* ``snippet``  — no page fetch; the search snippets are enough.
* ``full``     — fetch each page via Jina Reader (r.jina.ai) → clean Markdown
                 with images/tables inline. No intermediate model.
* ``summary``  — ``full`` + a small model writes a query-focused summary of
                 each page (a single stateless call, not a sub-agent).

Images referenced in the kept content are downloaded to real bytes from genuine
image URLs (capped per page). Unreachable references are dropped from the text
so it carries no dead links. The downloaded bytes are returned on the
``ExtractedPage``; the env forwards genuine figures to the vision agent through
the ``obs["media"]`` channel (the one perceive/retrieve use) in
``_record_web_media`` (#144). This is a network-facing module; all failures are
returned as status, never raised.

Env vars used: JINA_API_KEY (optional, higher rate limit), ANTHROPIC_API_KEY
(required only for ``summary`` mode).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

READER_ENDPOINT = "https://r.jina.ai/"
ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"
SUMMARY_MODEL = "claude-haiku-4-5"  # small/cheap; only used in summary mode
SUMMARY_MAX_INPUT_CHARS = 120_000   # trim very long pages before summarizing
IMAGE_MIN_BYTES = 3000              # smaller is almost certainly an icon/error page
MAX_IMAGES_PER_PAGE = 4             # cap downloads per page (see #136 cost note)

IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<url>[^)]+)\)")
# Genuine, model-readable image assets. Only the formats a vision model accepts
# (JPEG/PNG/GIF/WebP) — SVG/BMP are excluded: SVG in particular is rejected by
# Claude/OpenAI vision and is almost always a logo/icon, not a figure.
_IMAGE_EXT_RE = re.compile(r"\.(?:png|jpe?g|gif|webp)(?:[?#]|$)", re.IGNORECASE)
_VISION_CONTENT_TYPES = ("image/jpeg", "image/png", "image/gif", "image/webp")
# Decorative chrome (logos, icons, sprites, ads, tracking pixels) skipped so
# `full` mode doesn't ship a site logo as a figure. Matched on whole path
# segments / word boundaries — NOT free substrings: an earlier version used bare
# "ad" and dropped real figures ("gall_bladder", "gallbladder_noLabels") because
# "bladder" contains "ad". Keep tokens specific and boundary-anchored.
_DECORATIVE_RE = re.compile(
    r"(?<![a-z])(?:logo|icon|sprite|avatar|favicon|banner|"
    r"advert|tracking-?pixel|beacon|spacer|placeholder)(?![a-z])",
    re.IGNORECASE,
)

SUMMARY_PROMPT = """You are extracting the information from a web page that is \
relevant to a user's search query, for a surgical-AI agent to read.

## Search query
{query}

## Web page content (Markdown)
{content}

## Task
Write a focused summary of ONLY the parts of the page relevant to the query.
Keep the original facts, numbers, definitions, and step orderings verbatim where
they matter — do not generalize them away. If the page does not actually address
the query, say so in one line. Be concise; no preamble.

## Images
The page content contains images as Markdown references: ![caption](url).
Keep the references for images whose caption is relevant to the query (an
anatomical figure, a surgical-phase diagram, an instrument photo, a scoring
table image) — reproduce them verbatim as ![caption](url) in a "Relevant images"
section at the end, so a vision-capable agent can view them. Drop images that
are clearly decorative or unrelated (logos, icons, author photos, ads, tracking
pixels). Judge only by the caption/filename — you cannot see the images. If no
image is relevant, omit the section."""


@dataclass
class ExtractedImage:
    """One downloaded image.

    ``kind`` distinguishes a genuine image asset (``"figure"``, fetched directly
    from an image URL) from a ``"page_screenshot"`` (the Jina pageshot fallback
    re-rendered a non-image URL — a PDF or article page — into a PNG). A
    screenshot is NOT the referenced figure; callers must not present it as one.
    """

    caption: str
    url: str
    data: bytes | None = None       # actual bytes when fetched; None if unreachable
    content_type: str = ""
    via: str = ""                   # "direct" | "jina-pageshot" | ""
    kind: str = ""                  # "figure" | "page_screenshot" | ""
    status: str = ""


@dataclass
class ExtractedPage:
    """Content extracted from one result page."""

    url: str
    title: str
    text: str = ""                  # full Markdown, or the query-focused summary
    images: list[ExtractedImage] = field(default_factory=list)
    status: str = "ok"              # "ok" | error label


def _jina_headers(extra: dict | None = None) -> dict:
    headers = {"Accept": "text/plain"}
    key = os.environ.get("JINA_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if extra:
        headers.update(extra)
    return headers


def fetch_page(url: str, *, keep_images: bool = True, timeout: float = 30.0) -> tuple[str, str]:
    """Fetch a page as clean Markdown via Jina Reader. Returns (markdown, status).

    Never raises — records the error as status so one bad page does not stop a
    batch. status is "ok" or a short error label.
    """
    import requests  # lazy: only when extraction actually runs

    headers = _jina_headers({} if keep_images else {"X-Retain-Images": "none"})
    try:
        resp = requests.get(READER_ENDPOINT + url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.text, "ok"
    except Exception as exc:  # noqa: BLE001 — surface as status
        return "", f"{type(exc).__name__}: {exc}"


def summarize_page(query: str, markdown: str, *, timeout: float = 30.0) -> tuple[str, str]:
    """Query-focused summary of one page via a small model. Returns (summary, status).

    A single stateless request (not a sub-agent). Never raises.
    """
    import requests  # lazy

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return "", "no ANTHROPIC_API_KEY (required for summary mode)"
    prompt = SUMMARY_PROMPT.format(query=query, content=markdown[:SUMMARY_MAX_INPUT_CHARS])
    try:
        resp = requests.post(
            ANTHROPIC_ENDPOINT,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": SUMMARY_MODEL,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        return text, "ok" if text else "empty summary"
    except Exception as exc:  # noqa: BLE001
        return "", f"{type(exc).__name__}: {exc}"


def fetch_image_bytes(url: str, *, allow_pageshot: bool = False,
                      timeout: float = 30.0) -> tuple[bytes | None, str, str, str]:
    """Fetch the bytes behind an image reference.

    Returns ``(bytes|None, content_type, via, kind)``.

    Tier 1 — direct GET. Only counts as a real ``"figure"`` when the response
    is genuinely ``image/*`` (min size), i.e. the URL served an image asset.
    A URL that returns ``application/pdf`` or ``text/html`` is NOT an image and
    is rejected here — this is the fix for figures that were actually PDF /
    article pages.

    Tier 2 — Jina pageshot (only if ``allow_pageshot``). It re-renders ANY url
    into a PNG, so its result is labelled ``kind="page_screenshot"``, never a
    figure. Off by default: a page screenshot is not the referenced figure and
    must not be passed to the model as one.

    Never raises.
    """
    import requests  # lazy

    ua = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

    def _is_image(resp) -> bool:
        ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        # Only formats a vision model can actually read (excludes SVG/BMP).
        return (resp.status_code == 200 and ct in _VISION_CONTENT_TYPES
                and len(resp.content) >= IMAGE_MIN_BYTES)

    try:  # tier 1: direct — must be a genuine image asset
        r = requests.get(url, headers=ua, timeout=timeout)
        if _is_image(r):
            return r.content, r.headers.get("content-type", ""), "direct", "figure"
    except Exception:  # noqa: BLE001 — fall through
        pass

    if allow_pageshot:  # tier 2: page screenshot — NOT the figure, labelled as such
        try:
            r = requests.get(READER_ENDPOINT + url,
                             headers=_jina_headers({"X-Return-Format": "pageshot"}),
                             timeout=timeout, allow_redirects=True)
            if _is_image(r):
                return r.content, r.headers.get("content-type", ""), "jina-pageshot", "page_screenshot"
        except Exception:  # noqa: BLE001
            pass

    return None, "", "", ""


def download_images(markdown: str, *, allow_pageshot: bool = False,
                    max_images: int = MAX_IMAGES_PER_PAGE,
                    timeout: float = 30.0) -> list[ExtractedImage]:
    """Download up to ``max_images`` real image assets referenced in `markdown`.

    Only genuine image URLs are attempted (`.png/.jpg/...`); non-image refs are
    skipped rather than pageshot-rendered, which is what caused a single page
    (e.g. a YouTube watch page with ~95 non-image refs) to trigger ~95 failed
    fetches. Unreachable images get ``data=None``; ``extract_page`` then strips
    their reference from the text so the agent never sees a dead link.
    """
    out: list[ExtractedImage] = []
    seen: set[str] = set()
    for m in IMAGE_RE.finditer(markdown):
        if len(out) >= max_images:
            break
        caption, url = m.group("alt").strip(), m.group("url").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        # Skip decorative chrome (logos, icons, ads, tracking pixels) by URL —
        # so `full` mode doesn't ship a site logo as a figure.
        if _DECORATIVE_RE.search(url):
            continue
        # Skip refs that aren't real image assets unless pageshot recovery is on;
        # this bounds the cost (no fetch storm on nav/tracking-pixel refs).
        if not _IMAGE_EXT_RE.search(url) and not allow_pageshot:
            continue
        data, ct, via, kind = fetch_image_bytes(
            url, allow_pageshot=allow_pageshot, timeout=timeout
        )
        if data is None:
            out.append(ExtractedImage(caption=caption, url=url, status="dropped (unreachable)"))
        else:
            out.append(ExtractedImage(caption=caption, url=url, data=data, content_type=ct,
                                      via=via, kind=kind,
                                      status=f"ok ({len(data)} bytes, {kind}, via {via})"))
    return out


def strip_dead_image_refs(markdown: str, images: list[ExtractedImage]) -> str:
    """Remove the ![...](url) reference of every image that couldn't be fetched,
    so the agent never receives a dead image link. Reachable images keep theirs."""
    dead = {im.url for im in images if im.data is None}
    if not dead:
        return markdown

    def _sub(m: "re.Match[str]") -> str:
        return "" if m.group("url").strip() in dead else m.group(0)

    return IMAGE_RE.sub(_sub, markdown)


def extract_page(url: str, title: str, query: str, mode: str, *,
                 download: bool = True, allow_pageshot: bool = False,
                 timeout: float = 30.0) -> ExtractedPage:
    """Open one result page and return content per `mode` (full | summary).

    `snippet` mode never reaches here — it needs no page fetch.

    Images (when ``download``) are fetched only from genuine image URLs, capped
    per page. ``allow_pageshot`` additionally recovers blocked assets as page
    *screenshots* (labelled as such, not as figures) — off by default.
    """
    md, status = fetch_page(url, timeout=timeout)
    if status != "ok":
        return ExtractedPage(url=url, title=title, status=status)

    if mode == "summary":
        text, s_status = summarize_page(query, md, timeout=timeout)
        if s_status != "ok":
            return ExtractedPage(url=url, title=title, status=s_status)
    else:  # full
        text = md

    images = (
        download_images(text, allow_pageshot=allow_pageshot, timeout=timeout)
        if download else []
    )
    # Drop dead image references from the text the agent reads (never a dead link).
    text = strip_dead_image_refs(text, images)
    return ExtractedPage(url=url, title=title, text=text, images=images, status="ok")
