# web_search tool

A live web-search tool for the agent, replacing static knowledge with an
on-demand lookup. The agent decides *when* to search, writes the query, and
picks how deep to read the results.

## What it does

`web_search(query, mode)` runs the query against a search backend and returns
results at the depth the agent chooses via `mode`:

| mode | what the agent gets | cost |
|---|---|---|
| `snippet` (default) | ranked hits: title, url, snippet — no page open | free, fastest |
| `full` | opens the top pages → clean Markdown (+ figures, tables) | Jina fetch |
| `summary` | opens the top pages → a query-focused summary of each | Jina + a small LLM |

In `full`/`summary` the referenced **images are downloaded to real bytes** by
default (direct fetch; Jina-pageshot recovery when the origin returns 403).
Images that stay unreachable are dropped **and their `![...](url)` reference is
removed from the returned text**, so the agent never receives a dead link.

## Files

- `web_search.py` — the `WebSearchTool` (a `BaseTool`) + the swappable
  backends `SerperBackend` (default) and `SearxngBackend`.
- `web_extract.py` — the extraction step used by `full`/`summary`: Jina Reader
  page fetch, query-focused summary, and image-byte download.

## Backends

Both implement one interface — `search(query, max_results) -> list[SearchResult]` —
so the default is a one-line swap:

- **Serper** (default) — Google SERP API. Needs `SERPER_API_KEY`. Steadier
  run-to-run; no infra to host.
- **SearXNG** — self-hosted metasearch (Docker). Higher retrieval quality in
  our backend eval (nDCG@10 0.85 vs 0.76), but more run-to-run variance.

The default choice and the eval behind it live in `scripts/web_search_eval/`.

## How the agent gets it

`web_search` is **registry-gated** and **off by default** (issue #144). It is
registered in `envs/surgagentgym/env.py::_build_toolbox` only when the active
condition profile sets `enable_web_search: true`:

```yaml
# a condition YAML under configs/conditions/
enable_web_search: true
web_search_backend: serper        # or "searxng"
# searxng_url: http://localhost:8080   # when backend is searxng
```

When enabled, `web_search` appears in the observation's `available_tools` and
the agent can call it like any other tool.

## Setup — which API keys you need and where to get them

| Env var | Needed for | Where to get it | Free tier |
|---|---|---|---|
| `SERPER_API_KEY` | the default Serper search backend (all modes) | https://serper.dev — sign up, copy the key from the dashboard | 2,500 free queries |
| `JINA_API_KEY` | `full` / `summary` page fetch (optional) | https://jina.ai/reader — "API" tab; works without a key at 20 req/min, a free key raises it to 500 | 10M free tokens |
| `ANTHROPIC_API_KEY` | `summary` mode only (small-model summary) | https://console.anthropic.com — API keys | pay-as-you-go |

`snippet` mode needs only `SERPER_API_KEY`. `full` works with Serper (+ Jina,
optional). `summary` additionally needs `ANTHROPIC_API_KEY`. If you swap the
backend to SearXNG (`web_search_backend: searxng`), no Serper key is needed —
run a SearXNG instance instead (Docker; default `http://localhost:8080`).

```bash
export SERPER_API_KEY=...     # required for the default Serper backend
export JINA_API_KEY=...       # optional — higher Jina rate limit (full/summary)
export ANTHROPIC_API_KEY=...  # required only for summary mode
# or keep them in a gitignored .env and:  set -a; source .env; set +a
```

## Try it (no agent)

```bash
# search + extract + save, pick a mode
python scripts/try_search_and_extract.py "critical view of safety" --mode summary
# inspect what Jina returns for a URL
python scripts/try_jina_reader.py "https://en.wikipedia.org/wiki/Cholecystectomy"
```

## Tests

```bash
python -m pytest tests/test_web_search_tool.py           # tool + backends + modes
python -m pytest tests/test_env.py -k web_search         # registration gating
```

## Known limits / not done yet

- **Figures reach the agent via `obs["media"]`, not via `tool_result` ([#144]).**
  The route #142 assumed — images inside a `tool_result` block — does not work
  with the native contract (`tool_result_message` takes a string, and vLLM's
  `role=tool` rejects image blocks). Instead `env._record_web_media` writes the
  bytes under the per-episode artifact dir and pushes an image descriptor onto
  `_accumulated_media`, the same channel perceive overlays and retrieve frames
  use, so figures arrive in the next user message. Only `kind == "figure"` is
  forwarded; page screenshots are not. Recall is deliberately conservative:
  only URLs that *look* like image assets (`.png/.jpg/.gif/.webp`) are fetched,
  so figures served from extensionless CDN paths are skipped, and
  `allow_pageshot` (the recovery path for 403-blocked journal figures) has no
  caller today.
- **Figure bytes live outside the perceive artifact dir.** `_record_web_media`
  writes to `WEB_FIGURE_DIR` (default `tmp/web_figures/run-<jobid>/<task_id>/`,
  repo-relative and therefore persistent). perceive's root is pointed at
  node-local `/tmp` by the run scripts and is wiped when the job ends — fine for
  overlays, which the viewer redraws from the recorded proposals, but a fetched
  figure has no fallback: the bytes are the only copy and the source URL may rot.
- **No per-call cap on figures.** `MAX_IMAGES_PER_PAGE` is 4 and
  `extract_top_k` is 10, so one `full` call can inject up to 40 images. They
  land in `obs["media"]`, which the agent then caps at `max_frames` by uniform
  sampling — beyond that limit figures and perceive overlays compete for the
  same slots and the surplus is dropped silently.
- **No caching yet ([#137]).** Downloaded pages/images are *not* persisted —
  they live only for the duration of the call. Live search + Jina are
  non-deterministic, so an episode is not replayable until a cache lands (#137).
- **No blocked-page detection yet ([#143]).** Some sources (e.g. sages.org) sit
  behind a Cloudflare challenge; today the challenge page comes back as ordinary
  text (in `summary` mode the model usually notes it's not relevant). Explicit
  blocked-status detection + fallback is tracked in #143, not implemented here.
- **Summary relevance is caption-only.** The small model judges image relevance
  from the caption text, not the pixels.

[#135]: https://github.com/gengyuanmax/SurgAgentGym/issues/135
[#136]: https://github.com/gengyuanmax/SurgAgentGym/issues/136
[#137]: https://github.com/gengyuanmax/SurgAgentGym/issues/137
[#142]: https://github.com/gengyuanmax/SurgAgentGym/issues/142
[#143]: https://github.com/gengyuanmax/SurgAgentGym/issues/143
[#144]: https://github.com/gengyuanmax/SurgAgentGym/issues/144
