"""Web search tool (issues #135, #136).

The agent calls ``web_search(query, mode)`` whenever it needs external
knowledge. The tool runs the query against a search backend and returns the
top results; ``mode`` chooses how deep to go:

* ``snippet`` — ranked results as title/url/snippet only (no page fetch).
* ``full``    — open the top pages and return clean Markdown (+ images/tables).
* ``summary`` — open the top pages and return a query-focused summary of each.

The agent decides when to search, how to phrase the query, which mode to use,
and whether the results are enough. Extraction (``full``/``summary``) is
handled by :mod:`envs.surgagentgym.tools.web_extract`; in those modes the
referenced images are downloaded to real bytes and the genuine figures are
handed to a vision-capable agent through ``obs["media"]`` (issue #144).
"""

from __future__ import annotations

from dataclasses import dataclass

from surgagent.core.schema import ParameterSchema
from surgagent.toolbox.base import BaseTool, ToolResult

DEFAULT_MAX_RESULTS = 10
MODES = ("snippet", "full", "summary")
DEFAULT_MODE = "snippet"
DEFAULT_EXTRACT_TOP_K = 10  # how many result pages full/summary mode opens


@dataclass
class SearchResult:
    """One web search hit."""

    title: str
    url: str
    snippet: str


class SearxngBackend:
    """Queries a self-hosted SearXNG instance over its JSON API.

    SearXNG aggregates many search engines and returns already-ranked
    results. We take them in that order — no extra ranking here.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        import requests  # lazy: only needed when a search actually runs

        response = requests.get(
            f"{self.base_url}/search",
            params={"q": query, "format": "json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        hits = response.json().get("results", [])

        results: list[SearchResult] = []
        for hit in hits[:max_results]:
            results.append(
                SearchResult(
                    title=str(hit.get("title", "")).strip(),
                    url=str(hit.get("url", "")).strip(),
                    snippet=str(hit.get("content", "")).strip(),
                )
            )
        return results


class SerperBackend:
    """Queries Google results through the Serper API (https://serper.dev).

    Same shape as SearxngBackend so the two are interchangeable. Returns
    the organic results in Google's ranking — no extra ranking here.
    """

    def __init__(self, api_key: str, timeout: float = 10.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        import requests  # lazy: only needed when a search actually runs

        response = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": self.api_key},
            json={"q": query, "num": max_results},
            timeout=self.timeout,
        )
        response.raise_for_status()
        hits = response.json().get("organic", [])

        results: list[SearchResult] = []
        for hit in hits[:max_results]:
            results.append(
                SearchResult(
                    title=str(hit.get("title", "")).strip(),
                    url=str(hit.get("link", "")).strip(),
                    snippet=str(hit.get("snippet", "")).strip(),
                )
            )
        return results


def _format_results(query: str, results: list[SearchResult]) -> str:
    """Render results as a numbered list the agent reads."""
    if not results:
        return (
            f'Web search for "{query}" returned no results. '
            "Try rephrasing the query, or answer with what you already know."
        )
    lines = [f'Web search for "{query}" returned {len(results)} result(s):', ""]
    for i, r in enumerate(results, start=1):
        lines.append(f"{i}. {r.title}")
        lines.append(f"   {r.url}")
        if r.snippet:
            lines.append(f"   {r.snippet}")
        lines.append("")
    return "\n".join(lines).strip()


def _format_pages(query: str, pages: list, delivered: list | None = None) -> str:
    """Render extracted pages (full/summary mode) as text the agent reads.

    ``delivered`` is what ``env._record_web_media`` actually attached to the
    observation. The text names those figures per page so the model can tell
    which image belongs to which source — they arrive as bare images in the
    next user message, exactly like perceive's overlay, and perceive's
    description says so too. Counting ``p.images`` here instead would overstate:
    page screenshots and write failures are downloaded but never delivered.
    """
    ok = [p for p in pages if p.status == "ok"]
    if not ok:
        return (
            f'Web search for "{query}" found results but none could be opened. '
            "Try rephrasing the query, or answer with what you already know."
        )
    by_url: dict[str, list[str]] = {}
    for fig in delivered or []:
        by_url.setdefault(str(fig.get("source_url", "")), []).append(
            str(fig.get("caption", "")).strip()
        )
    lines = [f'Web search for "{query}" — extracted {len(ok)} page(s):', ""]
    n_shown = 0
    for i, p in enumerate(ok, start=1):
        lines.append(f"[{i}] {p.title}")
        lines.append(f"    {p.url}")
        lines.append("")
        lines.append(p.text)
        captions = [c for im in p.images for c in by_url.get(im.url, [])]
        if captions:
            n_shown += len(captions)
            lines.append("")
            lines.append(
                f"    ({len(captions)} figure(s) from this page are attached to "
                "this observation as images: "
                + "; ".join(c or "untitled" for c in captions)
                + ")"
            )
        lines.append("")
        lines.append("---")
    if n_shown:
        lines.append("")
        lines.append(
            f"{n_shown} figure(s) from the pages above are attached to this "
            "observation — look at them directly, they are not described in the text."
        )
    return "\n".join(lines).strip()


class WebSearchTool(BaseTool):
    """Search the open web for information to ground the agent's answer."""

    name = "web_search"
    description = (
        "Look a fact up on the open web. Use it for a "
        "knowledge gap — what a structure or instrument is called, what a "
        "criterion requires, what visually separates two candidates you are "
        "torn between — not "
        "for what is in the frame, which it cannot see. Write a focused query "
        "stating the fact you need, not a description of the image. If the task "
        "already lists the allowed answers, the list itself is not a gap: what "
        "you are missing is how to tell those answers apart on the screen. Modes "
        "trade speed for depth (see the mode parameter): 'snippet' returns "
        "each result's short blurb, 'full' opens the top pages for their whole "
        "text including tables and figures, 'summary' returns a query-focused "
        "summary of each. Results are third-party web pages — they can be "
        "generic, non-surgical, or out of date, some may fail to open, and "
        "'summary' can come back empty (fall back to 'full' or 'snippet' if it "
        "does). Weigh them as evidence rather than assume a page answers your "
        "exact case, then refine the query or answer from what you now know."
    )
    parameters = [
        ParameterSchema(
            name="query",
            type="string",
            description="The search query in natural language.",
            required=True,
        ),
        ParameterSchema(
            name="mode",
            type="string",
            description=(
                "How deep to go: 'snippet' (titles/urls/snippets only, no page "
                "open — fastest), 'full' (open the top pages, return full clean "
                "content with figures/tables), or 'summary' (open the top pages, "
                "return a query-focused summary of each). Use snippet to scan, "
                "full or summary when you need the actual page content."
            ),
            required=False,
            default=DEFAULT_MODE,
            enum=list(MODES),
        ),
    ]

    # Trajectory examples, mirroring PerceiveTool's usage suffix. Without
    # these the tool catalogue is lopsided: perceive ships worked examples and
    # web_search shipped prose only, so the model had a concrete script for
    # looking and none for looking things up. Debug runs on C3 called
    # web_search zero times across 75 trajectories while repeatedly writing
    # that it could not look anything up — the bad examples below target that
    # failure directly, and every good example ends in submit so the shape of
    # a complete trajectory is visible.
    #
    # Spell out arguments only for web_search itself; write every other tool as
    # ``tool(...)``. A tool's call shape is owned by its own schema and can be
    # rewritten per task — PerceiveTool swaps ``frame`` from the string
    # "current" to an integer index on multi-frame tasks via
    # ``params_schema_override``, so a concrete ``perceive(frame="current", …)``
    # here would contradict perceive's own (task-aware) description exactly
    # when the override is active. Keeping cross-tool references abstract also
    # avoids an N x M update every time a schema or task type is added.
    _USAGE_SUFFIX = (
        "\n\nTool-use trajectory examples:\n"
        "Bad example 1 — do NOT do this (the WORST pattern):\n"
        "Step 1: reasoning says \"I don't know what this instrument is called, "
        "and I can't look it up\", then submit(answer=<guess>)\n"
        "Why bad: you CAN look it up — web_search is in your tool list on "
        "every turn of this episode. Naming a knowledge gap and then guessing "
        "anyway is the single most costly mistake available to you here. Call "
        "web_search with that exact question instead.\n"
        "Bad example 2 — do NOT do this:\n"
        "Step 1: web_search(query=\"what instrument is in this image\")\n"
        "Why bad: web_search cannot see the frame. Queries that describe or "
        "refer to the image return nothing useful. Ask for the fact you are "
        "missing — for example the distinguishing features of a named "
        "instrument — and then match that description against the frame "
        "yourself.\n"
        "Bad example 3 — do NOT do this:\n"
        "Step 1: web_search(query=\"laparoscopic instruments\")\n"
        "Step 2: web_search(query=\"laparoscopic instruments list\")\n"
        "Why bad: a broad query and a near-identical rerun return the same "
        "generic pages. If the first result set did not answer you, change "
        "what you are asking for, not the wording.\n"
        "Bad example 4 — do NOT do this:\n"
        "Step 1: perceive(...) to resolve what a structure is CALLED\n"
        "Why bad: perceive returns unlabelled geometry and can never supply a "
        "name, a phase, or what a criterion requires. Route naming and "
        "criterion questions to web_search and visibility questions to "
        "perceive.\n"
        "Good example 1:\n"
        "Step 1: submit(answer=...)\n"
        "Why good: you already know the terms the answer needs and can see "
        "the evidence. web_search is optional; submitting without it is a "
        "correct trajectory whenever you can name no knowledge gap.\n"
        "Good example 2:\n"
        "Step 1: web_search(query=\"how to distinguish a bipolar forceps from "
        "a grasper in laparoscopic video\", mode=\"snippet\")\n"
        "Step 2: submit(answer=...)\n"
        "Why good: the gap was a discriminator between two candidates you had "
        "already named. One focused query supplied it, then the agent applied "
        "it to the frame and answered.\n"
        "Good example 3:\n"
        "Step 1: web_search(query=\"critical view of safety three criteria "
        "definition\", mode=\"summary\")\n"
        "Step 2: perceive(...)\n"
        "Step 3: submit(answer=...)\n"
        "Why good: the two tools closed different gaps in the right order — "
        "first what the criteria require, then whether this frame shows it. "
        "Establishing what to look for before looking is usually the cheaper "
        "order.\n"
        "Good example 4:\n"
        "Step 1: web_search(query=\"how does the clipping and cutting phase "
        "look different from gallbladder dissection in laparoscopic "
        "cholecystectomy video\", mode=\"snippet\")\n"
        "Step 2: web_search(query=\"what does the cystic plate look like after "
        "gallbladder dissection\", mode=\"full\")\n"
        "Step 3: submit(answer=...)\n"
        "Why good: the first query names the two candidates the frame left open "
        "and asks what separates them on screen; the second asks for something "
        "the first did not cover. Search again only when you can say what new "
        "fact you now need.\n"
        "Bad example 5 — do NOT do this:\n"
        "Step 1: web_search(query=\"phases of <procedure> in order\")\n"
        "Why bad: when the task lists the allowed phases, that list is already "
        "in front of you — a procedure-order page returns what you were handed "
        "and answers nothing. Your gap is which of those phases THIS frame "
        "shows, so ask what visually separates the two or three you are torn "
        "between."
    )

    def __init__(
        self,
        backend,
        max_results: int = DEFAULT_MAX_RESULTS,
        *,
        extract_top_k: int = DEFAULT_EXTRACT_TOP_K,
        download_images: bool = True,
        env=None,
    ) -> None:
        super().__init__(knowledge_base=None)
        self._backend = backend
        self._max_results = max_results
        self._extract_top_k = extract_top_k
        self._download_images = download_images
        self._env = env  # back-reference for media injection via _record_web_media (#144)

    @property
    def tool_schema(self):  # type: ignore[override]
        ts = super().tool_schema
        ts.description = self.description + self._USAGE_SUFFIX
        return ts

    def execute(self, query: str = "", mode: str = DEFAULT_MODE) -> ToolResult:
        query_str = str(query or "").strip()
        if not query_str:
            return ToolResult(
                output=None,
                success=False,
                error="web_search() requires a non-empty 'query'.",
            )
        mode = str(mode or DEFAULT_MODE).strip().lower()
        if mode not in MODES:
            return ToolResult(
                output=None,
                success=False,
                error=f"web_search() 'mode' must be one of {list(MODES)}, got {mode!r}.",
            )

        try:
            results = self._backend.search(query_str, self._max_results)
        except Exception as exc:  # noqa: BLE001 — surface any backend failure as a tool error
            return ToolResult(
                output=None,
                success=False,
                error=f"web_search() failed: {exc}",
            )

        # No hits at all: the same "no results" message for every mode — there
        # is nothing to open, so full/summary must not claim pages failed.
        if not results:
            return ToolResult(
                output=_format_results(query_str, results),
                success=True,
                metadata={"query": query_str, "mode": mode, "num_results": 0},
            )

        # snippet mode: the baseline lookup — no page fetch.
        if mode == "snippet":
            return ToolResult(
                output=_format_results(query_str, results),
                success=True,
                metadata={"query": query_str, "mode": mode, "num_results": len(results)},
            )

        # full / summary: open the top-k pages and extract their content.
        from envs.surgagentgym.tools.web_extract import extract_page

        pages = [
            extract_page(
                r.url, r.title, query_str, mode,
                download=self._download_images,
            )
            for r in results[: self._extract_top_k]
        ]

        # Hand real figures to the vision agent via obs["media"] (issue #144),
        # the same channel retrieve/perceive use. Only genuine figures are
        # forwarded (page screenshots are skipped inside _record_web_media).
        figures: list = []
        if self._env is not None and self._download_images:
            record = getattr(self._env, "_record_web_media", None)
            if callable(record):
                figures = record(pages) or []

        n_images = sum(len([im for im in p.images if im.data is not None]) for p in pages)
        return ToolResult(
            output=_format_pages(query_str, pages, figures),
            success=True,
            metadata={
                "query": query_str,
                "mode": mode,
                "num_results": len(results),
                "num_pages_extracted": sum(1 for p in pages if p.status == "ok"),
                "num_images_downloaded": n_images,
                "num_figures_delivered": len(figures),
                # Paths + captions of the figures actually shown. The bytes live
                # outside the rollout record, so without this the JSONL says only
                # "3 figures" and nothing downstream can show or audit which.
                "figures": figures,
            },
        )
