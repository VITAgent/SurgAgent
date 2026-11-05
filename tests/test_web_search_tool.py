"""Tests for the baseline ``web_search()`` tool (issue #135).

Covers:

* Tool schema: name and the single required ``query`` parameter.
* Input validation: empty query.
* Dispatch to the backend: query and max_results are forwarded.
* Output: numbered result list on hits, "no results" message when empty.
* Backend failure is surfaced as a tool error, not an exception.

Backend contract + failure modes (the part that talks to the network):

* SearXNG / Serper build the right request (URL, params/headers/payload)
  and parse their response shape into ``SearchResult`` objects.
* Missing fields default to empty strings; a missing results key yields [].
* ``max_results`` is honoured.
* HTTP errors and timeouts raise, and the tool surfaces them as a clean
  ``ToolResult(success=False)`` instead of crashing the agent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from envs.surgagentgym.tools.web_search import (
    SearchResult,
    SearxngBackend,
    SerperBackend,
    WebSearchTool,
)


class _FakeBackend:
    """Records calls and returns a fixed result list."""

    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self._results = list(results or [])
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        self.calls.append((query, max_results))
        return self._results[:max_results]


class _FailingBackend:
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        raise RuntimeError("backend down")


def test_schema_has_required_query_and_optional_mode():
    tool = WebSearchTool(backend=_FakeBackend())
    schema = tool.tool_schema
    assert schema.name == "web_search"
    by_name = {p.name: p for p in schema.parameters}
    assert set(by_name) == {"query", "mode"}
    assert by_name["query"].required is True
    # mode is optional (defaults to snippet) and constrained to the known modes
    assert by_name["mode"].required is False
    assert set(by_name["mode"].enum) == {"snippet", "full", "summary"}


def test_empty_query_is_rejected():
    tool = WebSearchTool(backend=_FakeBackend())
    result = tool.execute(query="   ")
    assert result.success is False
    assert "query" in result.error


def test_query_and_max_results_forwarded_to_backend():
    backend = _FakeBackend()
    tool = WebSearchTool(backend=backend, max_results=3)
    tool.execute(query="critical view of safety")
    assert backend.calls == [("critical view of safety", 3)]


def test_results_are_formatted_as_numbered_list():
    backend = _FakeBackend(
        [
            SearchResult(title="A", url="http://a", snippet="snippet a"),
            SearchResult(title="B", url="http://b", snippet="snippet b"),
        ]
    )
    tool = WebSearchTool(backend=backend)
    result = tool.execute(query="q")
    assert result.success is True
    assert "1. A" in result.output
    assert "http://a" in result.output
    assert "2. B" in result.output
    assert result.metadata["num_results"] == 2


def test_no_results_message():
    tool = WebSearchTool(backend=_FakeBackend([]))
    result = tool.execute(query="q")
    assert result.success is True
    assert "no results" in result.output.lower()
    assert result.metadata["num_results"] == 0


def test_backend_failure_is_surfaced_as_tool_error():
    tool = WebSearchTool(backend=_FailingBackend())
    result = tool.execute(query="q")
    assert result.success is False
    assert "backend down" in result.error


# --- Extraction modes (snippet / full / summary) ---------------------------


def test_default_mode_is_snippet_and_does_not_open_pages():
    backend = _FakeBackend(
        [SearchResult(title="A", url="http://a", snippet="snippet a")]
    )
    tool = WebSearchTool(backend=backend)
    result = tool.execute(query="q")  # no mode -> snippet
    assert result.success is True
    assert result.metadata["mode"] == "snippet"
    assert "1. A" in result.output  # the plain snippet list, no page content


def test_invalid_mode_is_rejected():
    tool = WebSearchTool(backend=_FakeBackend())
    result = tool.execute(query="q", mode="deep")
    assert result.success is False
    assert "mode" in result.error


def test_full_mode_opens_top_k_pages(monkeypatch: pytest.MonkeyPatch):
    from envs.surgagentgym.tools import web_extract

    backend = _FakeBackend(
        [
            SearchResult(title="A", url="http://a", snippet="sa"),
            SearchResult(title="B", url="http://b", snippet="sb"),
        ]
    )

    def _fake_extract(url, title, query, mode, download=True):
        return web_extract.ExtractedPage(
            url=url, title=title, text=f"CONTENT of {title}", status="ok"
        )

    monkeypatch.setattr(web_extract, "extract_page", _fake_extract)

    tool = WebSearchTool(backend=backend, extract_top_k=2)
    result = tool.execute(query="q", mode="full")
    assert result.success is True
    assert result.metadata["mode"] == "full"
    assert result.metadata["num_pages_extracted"] == 2
    assert "CONTENT of A" in result.output
    assert "CONTENT of B" in result.output


def test_delivered_figures_are_recorded_and_announced(monkeypatch: pytest.MonkeyPatch):
    """Figures handed to the env must show up in metadata AND in the text.

    Two separate contracts: the rollout JSONL needs the paths/captions (the
    bytes live outside the record, so counts alone cannot be audited later),
    and the model needs to be told the images it is about to receive belong to
    a specific page — they arrive as bare images in the next user message.
    Only figures the env actually delivered may be announced: page screenshots
    are downloaded but never forwarded.
    """
    from envs.surgagentgym.tools import web_extract

    backend = _FakeBackend([SearchResult(title="A", url="http://a", snippet="sa")])

    def _fake_extract(url, title, query, mode, download=True):
        return web_extract.ExtractedPage(
            url=url, title=title, text="CONTENT", status="ok",
            images=[
                web_extract.ExtractedImage(
                    caption="Fig 1. CVS", url="http://a/f1.png",
                    data=b"x" * 9000, content_type="image/png", kind="figure",
                ),
                web_extract.ExtractedImage(
                    caption="page shot", url="http://a/doc.pdf",
                    data=b"x" * 9000, content_type="image/png",
                    kind="page_screenshot",
                ),
            ],
        )

    monkeypatch.setattr(web_extract, "extract_page", _fake_extract)

    class _EnvStub:
        def _record_web_media(self, pages):
            return [{"caption": "Fig 1. CVS", "source_url": "http://a/f1.png",
                     "path": "/tmp/f1.png", "page": 0}]

    tool = WebSearchTool(backend=backend, extract_top_k=1, env=_EnvStub())
    result = tool.execute(query="q", mode="full")

    assert result.metadata["num_figures_delivered"] == 1
    assert result.metadata["num_images_downloaded"] == 2  # screenshot counted, not delivered
    assert result.metadata["figures"][0]["path"] == "/tmp/f1.png"
    assert "attached to this observation" in result.output
    assert "Fig 1. CVS" in result.output
    assert "page shot" not in result.output  # never announce what was not delivered


def test_no_env_means_no_figures_and_no_attachment_claim(monkeypatch: pytest.MonkeyPatch):
    """Without an env there is no obs["media"] channel, so nothing is attached."""
    from envs.surgagentgym.tools import web_extract

    backend = _FakeBackend([SearchResult(title="A", url="http://a", snippet="sa")])

    def _fake_extract(url, title, query, mode, download=True):
        return web_extract.ExtractedPage(
            url=url, title=title, text="CONTENT", status="ok",
            images=[web_extract.ExtractedImage(
                caption="Fig 1", url="http://a/f1.png", data=b"x" * 9000,
                content_type="image/png", kind="figure",
            )],
        )

    monkeypatch.setattr(web_extract, "extract_page", _fake_extract)
    result = WebSearchTool(backend=backend, extract_top_k=1).execute(query="q", mode="full")
    assert result.metadata["num_figures_delivered"] == 0
    assert result.metadata["figures"] == []
    assert "attached to this observation" not in result.output


def test_full_mode_no_results_uses_no_results_message():
    """full/summary with zero search hits must give the same 'no results'
    message as snippet mode — not 'found results but none could be opened'."""
    tool = WebSearchTool(backend=_FakeBackend([]))
    result = tool.execute(query="q", mode="full")
    assert result.success is True
    assert result.metadata["num_results"] == 0
    assert "no results" in result.output.lower()
    assert "none could be opened" not in result.output.lower()


def test_strip_dead_image_refs_removes_only_unreachable():
    """Unreachable image refs are stripped from the text; reachable ones stay."""
    from envs.surgagentgym.tools.web_extract import (
        ExtractedImage,
        strip_dead_image_refs,
    )

    md = "See ![good](http://ok/a.png) and ![bad](http://x/dead.png) here."
    images = [
        ExtractedImage(caption="good", url="http://ok/a.png", data=b"x" * 5000),
        ExtractedImage(caption="bad", url="http://x/dead.png", data=None),
    ]
    out = strip_dead_image_refs(md, images)
    assert "http://ok/a.png" in out          # reachable kept
    assert "http://x/dead.png" not in out    # dead ref removed


# --- Image fetch hardening (PR #145 review) --------------------------------


class _ImgResponse:
    """Stand-in for requests.Response with a content-type + body."""

    def __init__(self, content_type: str, body: bytes, status: int = 200) -> None:
        self.headers = {"content-type": content_type}
        self.content = body
        self.status_code = status


def test_fetch_rejects_pdf_and_html_as_figures(monkeypatch: pytest.MonkeyPatch):
    """A URL that serves application/pdf or text/html is NOT an image — the
    direct tier must reject it (the pageshot-as-figure bug)."""
    import requests

    from envs.surgagentgym.tools.web_extract import fetch_image_bytes

    monkeypatch.setattr(
        requests, "get",
        lambda *a, **k: _ImgResponse("application/pdf", b"%PDF-1.4" + b"x" * 9000),
    )
    data, ct, via, kind = fetch_image_bytes("http://x/Strasberg.pdf")  # pageshot off by default
    assert data is None and kind == ""  # not accepted as a figure


def test_fetch_accepts_real_image(monkeypatch: pytest.MonkeyPatch):
    import requests

    from envs.surgagentgym.tools.web_extract import fetch_image_bytes

    monkeypatch.setattr(
        requests, "get",
        lambda *a, **k: _ImgResponse("image/png", b"\x89PNG" + b"x" * 9000),
    )
    data, ct, via, kind = fetch_image_bytes("http://x/figure1.png")
    assert data is not None
    assert kind == "figure" and via == "direct"


def test_pageshot_labelled_as_screenshot_not_figure(monkeypatch: pytest.MonkeyPatch):
    """When the direct fetch isn't an image and pageshot is allowed, the result
    is labelled a page_screenshot — never a figure."""
    import requests

    from envs.surgagentgym.tools.web_extract import fetch_image_bytes

    def _fake_get(url, *a, **k):
        if url.startswith("https://r.jina.ai/"):
            return _ImgResponse("image/png", b"\x89PNG" + b"x" * 200000)  # re-render
        return _ImgResponse("text/html", b"<html>...</html>")  # origin is a page

    monkeypatch.setattr(requests, "get", _fake_get)
    data, ct, via, kind = fetch_image_bytes(
        "http://x/article.html", allow_pageshot=True
    )
    assert data is not None
    assert kind == "page_screenshot" and via == "jina-pageshot"


def test_download_images_skips_non_image_refs_and_caps(monkeypatch: pytest.MonkeyPatch):
    """Non-image refs are skipped (no fetch storm) and the per-page cap holds."""
    import requests

    from envs.surgagentgym.tools import web_extract

    calls = {"n": 0}

    def _fake_get(url, *a, **k):
        calls["n"] += 1
        return _ImgResponse("image/png", b"\x89PNG" + b"x" * 9000)

    monkeypatch.setattr(requests, "get", _fake_get)

    # 1 real image + 3 non-image refs (the YouTube-style noise) -> only 1 fetch.
    md = (
        "![f](http://x/fig.png) "
        "![n1](http://x/watch) ![n2](http://x/watch?v=2) ![n3](http://x/nav)"
    )
    imgs = web_extract.download_images(md, allow_pageshot=False)
    assert calls["n"] == 1
    assert [i.kind for i in imgs] == ["figure"]

    # cap: 6 real image refs, max_images=2 -> stops at 2.
    calls["n"] = 0
    md2 = " ".join(f"![f{i}](http://x/f{i}.png)" for i in range(6))
    imgs2 = web_extract.download_images(md2, max_images=2)
    assert len(imgs2) == 2


# --- Backend contract: request building + response parsing -----------------


class _FakeResponse:
    """Minimal stand-in for a requests.Response."""

    def __init__(self, json_body: dict, status: int = 200) -> None:
        self._body = json_body
        self.status_code = status

    def json(self) -> dict:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_searxng_builds_request_and_parses_results(monkeypatch: pytest.MonkeyPatch):
    import requests

    captured: dict = {}

    def _fake_get(url, params=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "results": [
                    {"title": "T1", "url": "http://a", "content": "snippet one"},
                    {"title": "T2", "url": "http://b", "content": "snippet two"},
                ]
            }
        )

    monkeypatch.setattr(requests, "get", _fake_get)

    backend = SearxngBackend(base_url="http://searx.test/")
    results = backend.search("critical view of safety", max_results=5)

    assert captured["url"] == "http://searx.test/search"
    assert captured["params"] == {"q": "critical view of safety", "format": "json"}
    assert results == [
        SearchResult(title="T1", url="http://a", snippet="snippet one"),
        SearchResult(title="T2", url="http://b", snippet="snippet two"),
    ]


def test_searxng_honours_max_results_and_missing_fields(monkeypatch: pytest.MonkeyPatch):
    import requests

    def _fake_get(url, params=None, timeout=None):
        return _FakeResponse(
            {"results": [{"url": "http://a"}, {"title": "B"}, {"content": "c"}]}
        )

    monkeypatch.setattr(requests, "get", _fake_get)

    backend = SearxngBackend()
    results = backend.search("q", max_results=2)

    assert len(results) == 2  # capped at max_results
    assert results[0] == SearchResult(title="", url="http://a", snippet="")


def test_searxng_missing_results_key_yields_empty(monkeypatch: pytest.MonkeyPatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResponse({}))

    assert SearxngBackend().search("q", max_results=5) == []


def test_searxng_http_error_propagates(monkeypatch: pytest.MonkeyPatch):
    import requests

    monkeypatch.setattr(
        requests, "get", lambda *a, **k: _FakeResponse({}, status=500)
    )

    with pytest.raises(RuntimeError):
        SearxngBackend().search("q", max_results=5)


def test_serper_builds_request_and_parses_results(monkeypatch: pytest.MonkeyPatch):
    import requests

    captured: dict = {}

    def _fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = json
        return _FakeResponse(
            {
                "organic": [
                    {"title": "T1", "link": "http://a", "snippet": "s1"},
                    {"title": "T2", "link": "http://b", "snippet": "s2"},
                ]
            }
        )

    monkeypatch.setattr(requests, "post", _fake_post)

    backend = SerperBackend(api_key="secret-key")
    results = backend.search("phases of cholecystectomy", max_results=8)

    assert captured["url"] == "https://google.serper.dev/search"
    assert captured["headers"] == {"X-API-KEY": "secret-key"}
    assert captured["payload"] == {"q": "phases of cholecystectomy", "num": 8}
    assert results == [
        SearchResult(title="T1", url="http://a", snippet="s1"),
        SearchResult(title="T2", url="http://b", snippet="s2"),
    ]


def test_serper_missing_organic_key_yields_empty(monkeypatch: pytest.MonkeyPatch):
    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **k: _FakeResponse({}))

    assert SerperBackend(api_key="k").search("q", max_results=5) == []


def test_serper_timeout_propagates(monkeypatch: pytest.MonkeyPatch):
    import requests

    def _raise_timeout(*a, **k):
        raise requests.exceptions.Timeout("timed out")

    monkeypatch.setattr(requests, "post", _raise_timeout)

    with pytest.raises(requests.exceptions.Timeout):
        SerperBackend(api_key="k").search("q", max_results=5)


def test_tool_surfaces_backend_timeout_cleanly(monkeypatch: pytest.MonkeyPatch):
    """End of the failure path: a real backend timeout must reach the agent
    as a tool error, never as an uncaught exception."""
    import requests

    def _raise_timeout(*a, **k):
        raise requests.exceptions.Timeout("timed out")

    monkeypatch.setattr(requests, "get", _raise_timeout)

    tool = WebSearchTool(backend=SearxngBackend())
    result = tool.execute(query="q")

    assert result.success is False
    assert "web_search() failed" in result.error
