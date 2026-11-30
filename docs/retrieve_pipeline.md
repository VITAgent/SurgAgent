# Retrieve Pipeline

The `retrieve()` tool is the agent's interface to the SurgWiki
knowledge base (Qdrant collection `surgagent_kb_v2`). This doc
describes the retrieval pipeline: what the agent sees, what runs
internally per call, and the per-episode budget.

For the source types and how the index is built, see
[`surgagent/knowledge_base/README.md`](../surgagent/knowledge_base/README.md).

---

## 1. Tool contract (what the agent sees)

```python
retrieve(
    query: str,                # natural-language knowledge need
    knowledge_type: enum,      # declarative | procedural | conditional | metacognitive
    source_type: enum,         # guideline | textbook | tutorial_video | case_record
)
```

Required fields:
- **query** — natural-language question, not a keyword string.
- **knowledge_type** — *epistemic* declaration. Logged as observable;
  does **not** filter results.
- **source_type** — hard restricts retrieval to that source (it's the
  KB filter, not a soft hint).

Returns: a single best-matching chunk as a natural-language narrative,
plus 1–4 attached frames (for `tutorial_video` and `case_record`
hits). On failure: a structured `ERROR` string the agent reads back
in the next turn — see §6.

---

## 2. Pipeline (per call)

```
                    query, source_type
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
    │ Qdrant text  │     │ Qdrant image │     │ BM25 sidecar │
    │ vector top-N │     │ vector top-N │     │ top-100      │
    │ FILTER:      │     │ FILTER:      │     │ FILTER:      │
    │ source_type  │     │ source_type  │     │ source_type  │
    │              │     │ if present   │     │ score > 0    │
    └──────┬───────┘     └──────┬───────┘     └──────┬───────┘
           │ rank_text          │ rank_image          │ rank_bm25
           └────────────────────┴────────────┬────────┘
                        ▼
              ┌────────────────────────┐
              │  union by unit_id      │
              │  fetch payloads for    │
              │  bm25-only items       │
              └──────────┬─────────────┘
                        ▼
              ┌────────────────────────┐
              │  RRF score             │
              │   = Σ 1/(k + r_i)      │
              │  r_i = 1-based rank    │
              │  over text/image/BM25  │
              │  k = 60                │
              └──────────┬─────────────┘
                        ▼
              ┌────────────────────────┐
              │  argsort, take top-30  │
              └──────────┬─────────────┘
                        ▼
              ┌────────────────────────┐
              │  jina-reranker-v2      │
              │  cross-encoder         │
              └──────────┬─────────────┘
                        ▼
              ┌────────────────────────┐
              │  argmax (no floor)     │
              │  → single best chunk   │
              └──────────┬─────────────┘
                        ▼
              [single KnowledgeUnit
               + frames in payload]
```

### Stage-by-stage

| Stage | Purpose | Notes |
|---|---|---|
| **text-vector top-100** | semantic text recall | Qdrant native filter on `source_type` (no Python post-filter); jina-v4 text vector |
| **image-vector top-100** | visual recall | Runs when the collection has the `image` named vector; same source filter. Tables and figures have one image vector per crop, tutorial clips one mean-pooled vector of their frames; Jina-v4 image vectors share the text embedding space |
| **BM25 top-100** | lexical recall | local sidecar; only chunks of the selected `source_type` are ranked (membership read from Qdrant with the same filter as the dense pass, cached per source); chunks without a lexical match (score 0) are not ranked |
| **union by unit_id** | combine pools | deduplicates text and image representations of the same table/chunk before scoring |
| **RRF (k=60)** | score-free fusion | sums `1/(60+r_i)` over text-vector, image-vector, and BM25 rankings, where `r_i` is the 1-based rank in ranking `i`; missing rankings contribute 0 |
| **top-30 by RRF** | cheap pool compression | drops the long tail before the expensive cross-encoder |
| **jina-reranker-v2** | final ordering | cross-attention over (query, doc); ~30 doc batch on GPU |
| **argmax** | single best | no floor — always return the top-1, even if rerank score is low |

The 2-stage funnel keeps cost flat: dense + BM25 are cheap (vector op +
local index), the cross-encoder runs over only the 30 best
candidates regardless of the corpus size.

### Why source-filter at the KB level (and not as a re-rank prior)

An earlier version returned a fixed *modality-diversified* pair
(1 video + 1 text). Agents, however, ask **source-specific knowledge
questions** — they explicitly want "the criterion in a guideline" or
"an example from a labeled case" (see §9). So the agent picks the
source upfront, the KB filters at query time, and the result is a
single best chunk within that source. This removes the cross-modality
ambiguity of the paired result.

---

## 3. Default source heuristic (in the tool's prompt)

The agent is told:

| Task it's solving | Recommended first call |
|---|---|
| Multi-label classification (tool_detection, triplet_detection) | `case_record` to see a labeled example |
| Phase recognition | `case_record` for a phase exemplar; or `tutorial_video` for procedural context |
| Criterion-scoring (cvs_assessment, skill_assessment) | `guideline` for the rubric |
| Anatomy / definition | `textbook` |
| "How is this surgical step performed" | `tutorial_video` |

If the first hit is partial or ambiguous, the agent is encouraged to
follow up on a *different* `source_type` for a complementary
perspective. This is the explicit triangulation pattern.

---

## 4. Per-episode budget

```
per source_type:  ≤ 2 calls
total per episode: no explicit cap (4 sources × 2 = 8 max)
within same source: a later call's query must be materially different
                    from every earlier one (cosine similarity < 0.95
                    over the KB's jina-v4 encoder)
```

Defaults live in `envs/surgagentgym/env.py`; a condition can override the
per-source budget and the enabled sources (see §8):

```python
MAX_RETRIEVE_CALLS_PER_SOURCE: int = 2
RETRIEVE_QUERY_SIM_THRESHOLD: float = 0.95
```

The dedup uses the same encoder the KB uses for dense recall, so the
similarity is computed in the same semantic space the retrieval cares
about.

### Example trajectory respecting the budget

```
turn 1: retrieve(query="criteria for CVS",        kt=declarative, src=guideline)        → ok
turn 2: retrieve(query="CVS scoring rubric",      kt=procedural,  src=guideline)        → ok (same src, ≠ query)
turn 3: retrieve(query="example of c1=2/2 frame", kt=declarative, src=case_record)      → ok (new src)
turn 4: retrieve(query="anatomical landmarks",    kt=declarative, src=textbook)         → ok
turn 5: retrieve(query="another guideline q",     kt=procedural,  src=guideline)        → BLOCKED
                                                                                          (per-source cap = 2)
```

---

## 5. Result attached to obs

### Narrative (what's appended to the agent's chat)

For a successful call:

```
For your query "<query>" (source_type=<src>), the knowledge base returned the following best-matching chunk.

Result — <LABEL>, <provenance>; relevance <score>.
Content: <chunk text>

[The frame(s) above are attached as images in the current observation. Look at them directly — do not rely solely on the textual description.]   ← only for tutorial_video / case_record
```

`<LABEL>` is one of `TEXT`, `VIDEO`, `CASE` and the provenance phrase
is source-specific:

| source_type | LABEL | provenance example |
|---|---|---|
| `guideline` | TEXT | `from the guideline "SAGES safe cholecystectomy", section "CVS criteria", page 412` |
| `textbook`  | TEXT | `from the textbook "Bailey & Love", section "Calot's triangle", page 73` |
| `tutorial_video` | VIDEO | `from tutorial video "surglavi/936aWgzZu-8", time range 18.6-26.4s, 4 of 7 frames sampled` |
| `case_record` | CASE | `from an annotated case clip (cholect50, triplet_detection), video VID01, frame at 23.0s, 1 representative frame shown` |

### Frame attachment

For `tutorial_video` and `case_record` hits, sampled frames are
appended to `obs["media"]` of the *same turn* (not the next turn) by
`env._record_retrieve_media()`, so the VLM sees the actual images
alongside the narrative.

| Task type | frames attached |
|---|---:|
| `tutorial_video` | up to 4 (uniformly subsampled within the clip) |
| `case_record` non-assessment (tool / phase / triplet) | 1 (URL anchor) |
| `case_record` assessment (cvs / skill ×3) | 4 (start + 2 midpoints + end of the assessment interval) |

This matches the training-annotation format: per-frame tasks have 1
GT image per sample; assessment tasks have 2-frame intervals (we
enrich to 4 for the KB).

---

## 6. ERROR responses (the agent's feedback loop)

When `retrieve()` is rejected, the tool returns
`ToolResult(success=False, error=<msg>)`. `StepEngine._build_outcome`
appends `[retrieve] ERROR: <msg>` to `chat`, which is part of the
next turn's observation — so the agent reads back exactly why and
can adjust.

| trigger | ERROR string |
|---|---|
| empty `query` | `retrieve() requires a non-empty 'query'.` |
| unknown `knowledge_type` | `retrieve() requires 'knowledge_type' to be one of [...]; got 'wisdom'.` |
| unknown `source_type` | `retrieve() requires 'source_type' to be one of [...]; got 'wikipedia'.` |
| KB internal error | `retrieve() failed: <upstream message>` |
| **per-source cap hit** | `retrieve budget exhausted for source_type='guideline': already called 2/2 time(s) on this source. Try a different source_type (textbook / tutorial_video / case_record), or submit your best answer.` (suggestion list dynamically excludes already-exhausted sources) |
| **exact duplicate query** | `Repeated retrieve call rejected: query is identical to the prior call on source_type='textbook'. Use a materially different query (different sub-question or complementary concept), or switch source_type.` |
| **near-paraphrase (cosine ≥ 0.95)** | `Near-duplicate retrieve query rejected: cosine similarity=0.972 ≥ 0.95 to the prior call on source_type='case_record'. Phrase a materially different question or pick another source_type.` |
| **all sources exhausted** | `retrieve budget exhausted for source_type='X': already called 2/2 time(s) on this source. All source_types are exhausted; submit your best answer.` |

Mirrors the perceive guard's feedback pattern: every rejection tells
the agent *which* rule fired, *current usage*, and *what to do next*.

---

## 7. Implementation map

| Layer | File | Role |
|---|---|---|
| Tool surface (agent-visible) | `envs/surgagentgym/tools/retrieve.py` | Schema, description, param validation, calls env guard + KB |
| Per-episode budget guard | `envs/surgagentgym/env.py:retrieve_guard_error` | Per-source cap + cosine dedup |
| KB query path | `surgagent/knowledge_base/qdrant_kb.py:search_top1_by_source` | Filter + RRF + rerank → top-1 |
| Frame injection into obs | `envs/surgagentgym/env.py:_record_retrieve_media` | Attaches 1–4 frames per hit |
| Narrative builder | `envs/surgagentgym/tools/retrieve.py:_build_narrative` + `_format_*_provenance` | Source-aware result text |

---

## 8. Configuration knobs

Lives in each retrieve-enabled condition YAML
(`configs/conditions/*.yaml`) under `retrieval:`:

```yaml
retrieval:
  rerank_enabled:    true                # gate the cross-encoder stage
  rerank_model_key:  jina-reranker-v2    # registry key in configs/kb/reranker_models.yaml
  prefetch_dense:    100                 # Qdrant top-N before fusion
  prefetch_bm25:     100                 # BM25 top-N before fusion
  rrf_k:             60                  # RRF dampening constant
  rerank_top_n:      30                  # docs sent to cross-encoder
  # optional, used by the ablation conditions:
  exclude_source_ids: [books]            # drop source ids from every pool
  max_calls_per_source: 2                # per-source retrieve() budget
  source_types: [guideline, textbook, tutorial_video, case_record]
```

Defaults mirror `DEFAULT_RETRIEVAL` in `qdrant_kb.py` and the constants in
`env.py`, so omitting a key still gives you the standard pipeline. The
retrieval ablations are ready-made conditions:

| Condition | Change vs. C2 |
|---|---|
| `C2-Open` | SurgWiki-Open: `exclude_source_ids: [books]` (no commercial reference textbooks) |
| `C2-Budget1` / `C2-Budget3` | `max_calls_per_source: 1` / `3` |
| `C2-NoCase` | `source_types` without `case_record` |

The tool description and schema follow `source_types` and
`max_calls_per_source`; with the defaults they are unchanged.

---

## 9. Empirical justification (why this design)

Internal analysis of 661 real `retrieve()` queries from earlier C2
pilot episodes (intent classes are not exclusive):

| Intent class | Fraction of queries |
|---|---:|
| Definition / criteria seeking ("what are the CVS criteria") | 95.3% |
| Prototype / typical pattern ("typical instruments in cholecystectomy") | 36.3% |
| Visual prior ("what does Calot dissection look like") | 31.8% |
| Procedural how-to | 2.9% |
| Demo / example ("show me a similar frame") | **0%** |

→ Agents ask **knowledge-level metacognitive questions**, not
ICL-style "find me a labeled example" demo queries. This is what
justifies the *case knowledge* framing for `case_record` (vs an
example bank) and the *single best chunk* contract (vs a top-K list).
