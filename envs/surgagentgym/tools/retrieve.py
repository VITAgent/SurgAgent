"""Unified knowledge-retrieval tool.

Replaces the previous source-indexed tools (search_guideline /
lookup_tutorial / retrieve_case / lookup) with a single ``retrieve()``
whose boundary is defined by cognitive function, not knowledge source.
"""

from __future__ import annotations

from typing import Any

from surgagent.core.schema import ParameterSchema
from surgagent.toolbox.base import BaseTool, ToolResult

KNOWLEDGE_TYPES: tuple[str, ...] = (
    "declarative",
    "procedural",
    "conditional",
    "metacognitive",
)

SOURCE_TYPES: tuple[str, ...] = (
    "guideline",
    "textbook",
    "tutorial_video",
    "case_record",
)

# Per-episode budget: retrieve() may be called at most this many times per
# source_type. Conditions can override it (retrieval.max_calls_per_source).
DEFAULT_MAX_CALLS_PER_SOURCE: int = 2

_SOURCE_GUIDE: dict[str, str] = {
    "guideline": (
        "clinical practice guidelines (SAGES, TG18, ...). Best for criteria / "
        "recommendations / dos and don'ts."
    ),
    "textbook": (
        "surgical textbooks (Bailey & Love, Gray's Anatomy, ...). Best for "
        "definitions / anatomy / underlying principles."
    ),
    "tutorial_video": (
        "narrated procedure videos with transcripts and frames. Best for "
        "step-level technique, instrument handling, intra-op visual cues."
    ),
    "case_record": (
        "short clips from annotated surgical datasets, each labeled with the GT "
        "for one specific task at one moment (phase name / tool set / triplet / "
        "CVS score / GOALS skill score). Best when you want to see what a "
        "particular ground-truth label looks like in practice — e.g. an example "
        "of the 'grasper retract gallbladder' triplet, or what a CVS c1=2/2 "
        "frame looks like."
    ),
}
_SOURCE_SHORT: dict[str, str] = {
    "guideline": "clinical practice guidelines",
    "textbook": "surgical textbooks",
    "tutorial_video": "narrated procedure videos with frames",
    "case_record": "annotated case clips",
}
_FIRST_CALL_HINTS: tuple[tuple[str, str], ...] = (
    (
        "case_record",
        "for a multi-label classification task like tool_detection or "
        "triplet_detection, start with case_record to see a labeled example",
    ),
    ("guideline", "for a criterion-scoring task like cvs_assessment, start with guideline"),
)
_TRIANGULATION_HINTS: tuple[tuple[str, str], ...] = (
    ("textbook", "textbook for the definition"),
    ("guideline", "guideline for criteria"),
    ("tutorial_video", "tutorial_video for technique"),
    ("case_record", "case_record for an annotated example"),
)
_FRAME_SOURCES: tuple[str, ...] = ("tutorial_video", "case_record")


def normalize_source_types(values: Any) -> tuple[str, ...]:
    """Validate a source_type subset and return it in canonical order."""
    requested = {str(v).strip().lower() for v in (values or []) if str(v).strip()}
    unknown = sorted(requested - set(SOURCE_TYPES))
    if unknown:
        raise ValueError(
            f"Unknown source_type(s) {unknown}; expected a subset of {list(SOURCE_TYPES)}."
        )
    if not requested:
        raise ValueError("At least one source_type must be enabled for retrieve().")
    return tuple(st for st in SOURCE_TYPES if st in requested)


def _join_choices(items: list[str]) -> str:
    if len(items) <= 2:
        return " or ".join(items)
    return ", ".join(items[:-1]) + ", or " + items[-1]


def build_retrieve_description(
    source_types: tuple[str, ...] = SOURCE_TYPES,
    max_calls_per_source: int = DEFAULT_MAX_CALLS_PER_SOURCE,
) -> str:
    """Agent-facing description of retrieve() for the enabled sources and budget.

    With all four sources and the default budget this is the description used
    in the paper's experiments; ablations drop the parts that refer to a
    disabled source and state their budget.
    """
    lines = [
        "Retrieve a single best-matching knowledge chunk to ground your reasoning in "
        "surgical literature and procedure videos. Call retrieve whenever your "
        "knowledge of definitions, criteria, step sequences, scoring rubrics, or "
        "anatomy is uncertain.",
        "",
        "On every call you must declare two things:",
        "  - knowledge_type: the *kind* of knowledge you need (logged for analysis; "
        "does NOT filter results).",
        "      * declarative   — facts / definitions / anatomy.",
        "      * procedural    — step sequences / techniques / workflow.",
        "      * conditional   — context-dependent patterns, complications, "
        "when-to-deviate rules.",
        "      * metacognitive — knowledge-gap awareness / when to defer.",
        "  - source_type: WHICH knowledge source to search. Choose ONE; retrieval is "
        "hard-restricted to that source.",
    ]
    lines += [f"      * {st:<14} — {_SOURCE_GUIDE[st]}" for st in source_types]

    first_call = (
        "Default first call: pick the source whose chunks most directly align with "
        "the answer format you need"
    )
    hints = [text for st, text in _FIRST_CALL_HINTS if st in source_types]
    first_call += f" (e.g. {'; '.join(hints)})." if hints else "."
    first_call += (
        " If the first hit is partial or ambiguous, follow up on a different "
        "source_type for complementary perspective."
    )

    k = int(max_calls_per_source)
    budget = f"Budget: up to {k} {'call' if k == 1 else 'calls'} per source_type (no global cap)."
    if k == 2:
        budget += (
            " Two calls on the same source_type must use materially different "
            "queries — near-paraphrase repeats are rejected."
        )
    elif k > 2:
        budget += (
            " Repeated calls on the same source_type must use materially different "
            "queries — near-paraphrase repeats are rejected."
        )
    triangulation = [text for st, text in _TRIANGULATION_HINTS if st in source_types]
    if len(source_types) > 1:
        budget += (
            " Across calls, prefer DIFFERENT source_types to triangulate "
            f"(e.g. {', '.join(triangulation)})."
        )

    query_style = (
        "Write each query as a natural-language knowledge need, not a raw "
        "observation or keyword string. The system runs hybrid dense + BM25 "
        "recall, RRF fusion, and cross-encoder rerank internally, and returns "
        "the single best chunk"
    )
    frame_sources = [st for st in _FRAME_SOURCES if st in source_types]
    query_style += (
        f"; for {' and '.join(frame_sources)} hits, sampled frames are attached "
        "as images in the same observation."
        if frame_sources
        else "."
    )

    lines += [
        "",
        "When to call retrieve. Call it when you need a definition, criterion, "
        "prototypical visual pattern, or a labeled example you can't confidently "
        "produce yourself. Skip retrieve when the answer is straightforwardly "
        "visible in the observation, when an earlier retrieve call already gave "
        "you sufficient grounding, or when the task only requires general "
        "reasoning rather than domain knowledge.",
        "",
        first_call,
        "",
        budget,
        "",
        query_style,
    ]
    return "\n".join(lines)


def build_retrieve_parameters(
    source_types: tuple[str, ...] = SOURCE_TYPES,
) -> list[ParameterSchema]:
    """Parameter schema of retrieve() for the enabled sources."""
    source_choices = _join_choices(
        [f"'{st}' ({_SOURCE_SHORT[st]})" for st in source_types]
    )
    return [
        ParameterSchema(
            name="query",
            type="string",
            description=(
                "Natural-language knowledge need. Describe the information "
                "you need to answer the task, not the visual evidence you "
                "see."
            ),
            required=True,
        ),
        ParameterSchema(
            name="knowledge_type",
            type="string",
            description=(
                "Epistemic declaration of the kind of knowledge you "
                "need: 'declarative' (facts / definitions / anatomy), "
                "'procedural' (step sequences / techniques / workflow), "
                "'conditional' (context-dependent patterns / "
                "complications / deviations), or 'metacognitive' "
                "(knowledge-gap awareness / when to defer). Required on "
                "every call; logged as an observable, does NOT filter "
                "retrieval results."
            ),
            required=True,
            enum=list(KNOWLEDGE_TYPES),
        ),
        ParameterSchema(
            name="source_type",
            type="string",
            description=(
                "Which knowledge source to search. Required and "
                f"hard-restricts retrieval: {source_choices}. "
                "Pick the source whose chunks would best answer your "
                "query; vary source_type across multiple calls to "
                "triangulate."
            ),
            required=True,
            enum=list(source_types),
        ),
    ]


def _format_text_provenance(md: dict[str, Any], source_type: str) -> str:
    """Compose a human-readable provenance phrase for a text chunk.

    Examples:
        "from the textbook \"Bailey & Love's Short Practice of Surgery\",
         section \"Critical View of Safety\", page 412"
        "from the guideline \"SAGES safe cholecystectomy\""
    """
    bits: list[str] = []
    article = "the textbook" if source_type == "textbook" else "the guideline"
    title = (md.get("title") or "").strip()
    if title:
        bits.append(f"from {article} \"{title}\"")
    else:
        bits.append(f"from a {source_type}")
    section = (md.get("section_heading") or "").strip()
    if section:
        bits.append(f"section \"{section}\"")
    page = md.get("page_num")
    if page is not None:
        bits.append(f"page {page}")
    pub = md.get("publication_date")
    if pub:
        bits.append(f"published {pub}")
    return ", ".join(bits)


def _format_case_record_provenance(md: dict[str, Any]) -> str:
    """Provenance phrase for case_record chunks (annotated case clips).

    Captures the dataset, task, video id, time, and frame count so the
    agent knows this is a labeled case rather than a textbook excerpt
    or a tutorial.

    Examples:
        "from an annotated case clip (cholect50, triplet_detection),
         video VID01, frame at 23.0s, 1 representative frame shown"
        "from an annotated case clip (cholec80-CVS, cvs_assessment),
         video video02, interval 0.0-1226.0s, 4 frames shown"
    """
    bits: list[str] = []
    dataset = (md.get("dataset") or "").strip()
    task = (md.get("task") or "").strip()
    src_label = ", ".join(p for p in (dataset, task) if p) or "case_record"
    bits.append(f"from an annotated case clip ({src_label})")
    video_id = (md.get("video_id") or "").strip()
    if video_id:
        bits.append(f"video {video_id}")
    start = md.get("start_sec")
    end = md.get("end_sec")
    if start is not None:
        try:
            s, e = float(start), float(end) if end is not None else float(start)
            if e > s:
                bits.append(f"interval {s:.1f}-{e:.1f}s")
            else:
                bits.append(f"frame at {s:.1f}s")
        except (TypeError, ValueError):
            pass
    n_imgs = len(md.get("image_paths") or [])
    if n_imgs == 1:
        bits.append("1 representative frame shown")
    elif n_imgs > 1:
        bits.append(f"{n_imgs} frames shown (start + interior + end of interval)")
    return ", ".join(bits)


def _format_video_provenance(md: dict[str, Any]) -> str:
    """Compose a human-readable provenance phrase for a video chunk.

    Examples:
        "from tutorial video \"surglavi/tutorial_lap_chole_42\",
         time range 12.5-18.2s, 4 of 16 frames sampled (shown as
         images in the current observation)"
    """
    bits: list[str] = []
    dataset = (md.get("dataset") or "").strip()
    video_id = (md.get("video_id") or "").strip() or "unknown"
    label = f"{dataset}/{video_id}" if dataset else video_id
    bits.append(f"from tutorial video \"{label}\"")
    start = md.get("start_sec")
    end = md.get("end_sec")
    if start is not None and end is not None:
        bits.append(f"time range {float(start):.1f}-{float(end):.1f}s")
    n_shown = len(md.get("image_paths") or [])
    n_total = md.get("n_total_frames") or n_shown
    if n_shown > 0:
        bits.append(
            f"{n_shown} of {n_total} frames sampled "
            f"(shown as images in the current observation)"
        )
    return ", ".join(bits)


def _build_narrative(query: str, source_type: str, results: list) -> str:
    """Compose the natural-language tool output the agent reads.

    The new pipeline returns at most one chunk (best-by-rerank within
    the source the agent picked). Narrative reflects that.
    """
    if not results:
        return (
            f"retrieve query \"{query}\" with source_type={source_type!r} "
            f"returned no matching chunk. The knowledge base has no "
            f"entry of that source matching this query. Try a different "
            f"source_type, rephrase the query, or decide based on what "
            f"you already have."
        )

    r = results[0]
    md = dict(r.metadata or {})
    res_source_type = (r.source_type or "").lower()
    score = float(r.score or 0.0)
    text = (r.text or "").strip()
    if len(text) > 1500:
        text = text[:1500] + " […truncated]"

    if res_source_type == "tutorial_video":
        provenance = _format_video_provenance(md)
        label = "VIDEO"
    elif res_source_type == "case_record":
        provenance = _format_case_record_provenance(md)
        label = "CASE"
    else:
        provenance = _format_text_provenance(md, res_source_type)
        label = "TEXT"

    out = [
        f"For your query \"{query}\" (source_type={res_source_type}), "
        f"the knowledge base returned the following best-matching chunk."
        f"\n\nResult — {label}, {provenance}; relevance {score:.2f}."
        f"\nContent: {text}"
    ]
    if res_source_type in {"tutorial_video", "case_record"}:
        out.append(
            "\nThe frame(s) above are attached as images in the current "
            "observation. Look at them directly — do not rely solely on "
            "the textual description."
        )
    return "\n".join(out)


class RetrieveTool(BaseTool):
    """Single unified knowledge-retrieval tool exposed to the agent.

    Design
    ------
    * ``query``          semantic search target against the KB.
    * ``knowledge_type`` required epistemic declaration. Logged as an
                         observable signal of agent cognition but has
                         **no effect** on Qdrant retrieval mechanics --
                         the agent's classification is deliberately
                         decoupled from the KB's chunk labels.

    Per-condition ``knowledge_type`` whitelisting (issue #50) is opt-in
    via the constructor's ``allowed_knowledge_types`` argument. When the
    whitelist is set, disallowed declarations return
    ``ToolResult(success=False)`` from ``execute()`` -- tool-side
    self-check, the first in the codebase. When ``None`` (the default),
    all four knowledge types are accepted.
    """

    name = "retrieve"
    description = build_retrieve_description()
    parameters = build_retrieve_parameters()

    def __init__(
        self,
        knowledge_base: Any = None,
        *,
        allowed_knowledge_types: list[str] | tuple[str, ...] | None = None,
        env: Any = None,
        source_types: list[str] | tuple[str, ...] = SOURCE_TYPES,
        max_calls_per_source: int = DEFAULT_MAX_CALLS_PER_SOURCE,
    ) -> None:
        super().__init__(knowledge_base=knowledge_base)
        # Enabled sources and per-source budget (ablations narrow these); the
        # agent-facing description and schema follow them.
        self._source_types = normalize_source_types(source_types)
        self.max_calls_per_source = int(max_calls_per_source)
        if self.max_calls_per_source < 1:
            raise ValueError("max_calls_per_source must be at least 1")
        self.description = build_retrieve_description(
            self._source_types, self.max_calls_per_source
        )
        self.parameters = build_retrieve_parameters(self._source_types)
        # Optional back-reference: enables per-episode call budgeting via
        # env.retrieve_guard_error / env.record_retrieve_call. None when the
        # tool is built in a context without an owning env (toolbox server).
        self._env = env
        if allowed_knowledge_types is None:
            self._allowed_types: tuple[str, ...] | None = None
        else:
            normalised: list[str] = []
            for value in allowed_knowledge_types:
                key = str(value or "").strip().lower()
                if not key:
                    continue
                if key not in KNOWLEDGE_TYPES:
                    raise ValueError(
                        f"Unknown knowledge_type {value!r} in "
                        f"allowed_knowledge_types. Expected any of "
                        f"{list(KNOWLEDGE_TYPES)}."
                    )
                if key not in normalised:
                    normalised.append(key)
            self._allowed_types = tuple(normalised)

    @property
    def source_types(self) -> tuple[str, ...]:
        """Sources this tool may search (all four unless a condition narrows them)."""
        return self._source_types

    @property
    def allowed_knowledge_types(self) -> tuple[str, ...] | None:
        """Condition-scoped whitelist (``None`` means all types allowed)."""
        return self._allowed_types

    def execute(
        self,
        query: str = "",
        knowledge_type: str = "",
        source_type: str = "",
    ) -> ToolResult:
        # Budget guards are run AFTER param validation (below) so that we
        # have a normalized source_type to feed into the per-source cap +
        # semantic-dedup checks. See after the validation block.

        query_str = str(query or "").strip()
        if not query_str:
            return ToolResult(
                output=None,
                success=False,
                error="retrieve() requires a non-empty 'query'.",
            )

        kt_raw = str(knowledge_type or "").strip()
        kt = kt_raw.lower()
        if kt not in KNOWLEDGE_TYPES:
            return ToolResult(
                output=None,
                success=False,
                error=(
                    f"retrieve() requires 'knowledge_type' to be one of "
                    f"{list(KNOWLEDGE_TYPES)}; got {kt_raw!r}."
                ),
            )

        if self._allowed_types is not None and kt not in self._allowed_types:
            return ToolResult(
                output=None,
                success=False,
                error=(
                    f"knowledge_type={kt!r} is not available in the "
                    f"current condition. Allowed types: "
                    f"{list(self._allowed_types)}."
                ),
                metadata={
                    "observable": {
                        "knowledge_type": kt,
                        "allowed_knowledge_types": list(self._allowed_types),
                        "gated": True,
                    },
                },
            )

        st_raw = str(source_type or "").strip()
        st = st_raw.lower()
        if st not in self._source_types:
            return ToolResult(
                output=None,
                success=False,
                error=(
                    f"retrieve() requires 'source_type' to be one of "
                    f"{list(self._source_types)}; got {st_raw!r}."
                ),
                metadata={"observable": {"knowledge_type": kt}},
            )

        if self.kb is None:
            return ToolResult(
                output=None,
                success=False,
                error="retrieve() cannot run: no knowledge base is attached.",
                metadata={"observable": {"knowledge_type": kt, "source_type": st}},
            )

        # Per-source cap + semantic-dedup guard (env-side, since the call
        # history persists across toolbox rebuilds). Pass the KB's encoder
        # so the env can compute cosine similarity to prior queries on the
        # same source.
        if self._env is not None:
            encode_fn = None
            encoder = getattr(self.kb, "_encoder", None)
            if encoder is not None and hasattr(encoder, "encode_one"):
                encode_fn = encoder.encode_one
            guard_error = self._env.retrieve_guard_error(
                query=query_str, source_type=st, encode_fn=encode_fn,
            )
            if guard_error is not None:
                return ToolResult(
                    output=None,
                    success=False,
                    error=guard_error,
                    metadata={
                        "retrieve_guardrail": {
                            "blocked": True,
                            "reason": guard_error,
                            "source_type": st,
                        },
                        "observable": {
                            "knowledge_type": kt,
                            "source_type": st,
                            "gated": True,
                        },
                    },
                )

        try:
            results = self.kb.retrieve(query_str, source_type=st)
        except Exception as exc:  # noqa: BLE001 — surface any KB failure as tool error
            return ToolResult(
                output=None,
                success=False,
                error=f"retrieve() failed: {exc}",
                metadata={"observable": {"knowledge_type": kt, "source_type": st}},
            )

        n_frames_injected = 0
        if self._env is not None:
            self._env.record_retrieve_call(
                query=query_str, knowledge_type=kt, source_type=st,
            )
            # Surface video frames from tutorial_video hits into obs["media"]
            # so the VLM sees them in the same turn (mirrors how perceive
            # injects its overlay). Text-only hits don't need image media.
            n_frames_injected = self._env._record_retrieve_media(
                query=query_str, results=results
            )

        narrative = _build_narrative(query_str, st, results)

        return ToolResult(
            output=narrative,
            success=True,
            metadata={
                "observable": {
                    "knowledge_type": kt,
                    "source_type": st,
                    "num_results": len(results),
                    "n_video_frames_attached": n_frames_injected,
                },
            },
        )
