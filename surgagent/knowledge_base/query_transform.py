"""Query rewriting + HyDE — system-internal transforms in front of retrieval (#90).

Per the #88 retrieve() contract the agent is responsible only for
articulating a knowledge need; vocabulary bridging between agent
language and KB document language lives in this module.

Two orthogonal transforms are exposed:

* :class:`QueryRewriterProtocol` — rewrites a query into a small set of
  paraphrases (not including the original). The rewriter does *not*
  pick which one wins; the retrieval layer runs all of them and merges
  the candidate pools.
* :class:`HyDEGeneratorProtocol` — generates a hypothetical answer
  chunk (Hypothetical Document Embedding). Used as an additional dense
  query, alongside the original.

Both default to OFF in :class:`QdrantKnowledgeBase`. They live here so
the same logic is available outside the KB (e.g. for offline ablation
sweeps or for the embed_server's own /rewrite endpoint, future).

Backends
--------
- :class:`RuleBasedRewriter` — deterministic, reads
  ``configs/kb/synonym_dict.yaml``. Cheap, ablation-friendly.
- :class:`LLMRewriter` — calls an OpenAI-compatible
  ``/chat/completions`` endpoint with a fixed JSON-output prompt.
- :class:`HybridRewriter` — rules first, then top up with LLM
  paraphrases until ``max_paraphrases``.
- :class:`LLMHyDE` — same OpenAI-compatible endpoint, different prompt.

Token-overlap filter
--------------------
Both rewriter backends post-filter their output: a paraphrase whose
token-set Jaccard similarity to the original query falls below
``min_token_overlap`` is dropped. This guards against an LLM that
silently introduces a new procedure or constraint.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

DEFAULT_QUERY_TRANSFORM_CONFIG = (
    Path(__file__).resolve().parent.parent.parent
    / "configs"
    / "kb"
    / "query_transform.yaml"
)
DEFAULT_SYNONYM_DICT_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "configs"
    / "kb"
    / "synonym_dict.yaml"
)

# Tokeniser: 1+ letter / digit / '&' / hyphen / apostrophe so that
# single-letter tokens ("a", "I") and ampersanded abbreviations ("I&A",
# "Q&A") are captured. The leading character must be alphabetic so we
# don't pull in raw numbers or punctuation.
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9&'-]*")


# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------


def load_query_transform_config(
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate ``configs/kb/query_transform.yaml``.

    The YAML is the single source of truth for the rewriter / HyDE
    wiring; tests construct backends directly via ``__init__`` and skip
    this loader.
    """
    import yaml

    p = Path(path) if path else DEFAULT_QUERY_TRANSFORM_CONFIG
    if not p.exists():
        raise FileNotFoundError(f"Query transform config not found at {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"Query transform config root must be a mapping, got {type(raw).__name__}"
        )
    return raw


def load_synonym_dict(
    path: str | Path | None = None,
) -> dict[str, list[str]]:
    """Load the surgical synonym dictionary as ``term -> [expansion, ...]``."""
    import yaml

    p = Path(path) if path else DEFAULT_SYNONYM_DICT_PATH
    if not p.exists():
        raise FileNotFoundError(f"Synonym dict not found at {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"Synonym dict root must be a mapping, got {type(raw).__name__}"
        )
    out: dict[str, list[str]] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"synonym_dict key must be str, got {type(key).__name__}")
        if isinstance(value, str):
            out[key.strip().lower()] = [value]
        elif isinstance(value, list):
            cleaned = [str(v).strip() for v in value if str(v).strip()]
            if cleaned:
                out[key.strip().lower()] = cleaned
        else:
            raise ValueError(
                f"synonym_dict[{key!r}] must be str or list[str], got {type(value).__name__}"
            )
    return out


# ---------------------------------------------------------------------------
# Tokenisation / overlap filter
# ---------------------------------------------------------------------------


def _tokens(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text or "")}


def _token_overlap(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _canon_token_key(text: str) -> tuple[str, ...]:
    """Order-independent canonical form of ``text``'s token bag.

    ``_tokens`` returns a set whose iteration order is hash-dependent,
    so any string built by ``" ".join(_tokens(...))`` is non-
    deterministic across processes / Python builds. ``sorted`` here
    guarantees two equivalent token bags compare equal regardless of
    insertion / hash order.
    """
    return tuple(sorted(_tokens(text)))


def _filter_paraphrases(
    original: str,
    candidates: list[str],
    *,
    min_overlap: float,
) -> list[str]:
    """Drop empty / duplicate / too-divergent paraphrases."""
    seen_keys: set[tuple[str, ...]] = set()
    out: list[str] = []
    canon_original = _canon_token_key(original)
    seen_keys.add(canon_original)
    for c in candidates:
        cleaned = (c or "").strip()
        if not cleaned:
            continue
        canon_cleaned = _canon_token_key(cleaned)
        # Skip if the token bag matches the original or a prior accept
        # — this catches case / punctuation / whitespace permutations.
        if canon_cleaned in seen_keys:
            continue
        if _token_overlap(original, cleaned) < min_overlap:
            logger.debug(
                "rewriter: dropped %r (overlap %.2f < %.2f)",
                cleaned, _token_overlap(original, cleaned), min_overlap,
            )
            continue
        out.append(cleaned)
        seen_keys.add(canon_cleaned)
    return out


# ---------------------------------------------------------------------------
# Rewriter protocol + backends
# ---------------------------------------------------------------------------


class QueryRewriterProtocol(Protocol):
    """Rewrite ``query`` into a list of paraphrases (excluding the original)."""

    def rewrite(self, query: str) -> list[str]:
        ...


@dataclass
class RuleBasedRewriter:
    """Deterministic rewriter over a curated synonym dictionary.

    For every dictionary key found in the query (whole-word, case-
    insensitive), we emit one paraphrase per expansion. Result is
    capped at ``max_paraphrases`` and post-filtered for token overlap.
    """

    synonym_dict: dict[str, list[str]]
    max_paraphrases: int = 3
    min_token_overlap: float = 0.30
    # Compiled patterns are cached on first use.
    _patterns: dict[str, re.Pattern] = field(default_factory=dict, init=False, repr=False)

    def _pattern(self, key: str) -> re.Pattern:
        if key not in self._patterns:
            # Whole-word match, case-insensitive. Multi-word keys still work
            # because \b sits at the outer boundaries only.
            self._patterns[key] = re.compile(rf"\b{re.escape(key)}\b", re.IGNORECASE)
        return self._patterns[key]

    def rewrite(self, query: str) -> list[str]:
        if not query:
            return []
        candidates: list[str] = []
        # Sort by descending key length so multi-word keys hit before
        # single-word substrings of them.
        for key in sorted(self.synonym_dict, key=len, reverse=True):
            pat = self._pattern(key)
            if not pat.search(query):
                continue
            for expansion in self.synonym_dict[key]:
                candidate = pat.sub(expansion, query, count=1)
                candidates.append(candidate)
                if len(candidates) >= self.max_paraphrases * 4:
                    break
            if len(candidates) >= self.max_paraphrases * 4:
                break
        filtered = _filter_paraphrases(
            query, candidates, min_overlap=self.min_token_overlap
        )
        return filtered[: self.max_paraphrases]


@dataclass
class LLMRewriter:
    """Paraphrase via an OpenAI-compatible ``/chat/completions`` endpoint.

    Output contract: the LLM must reply with a JSON object
    ``{"paraphrases": [<str>, ...]}``. Anything else is rejected; the
    rewriter falls back to an empty paraphrase list rather than
    propagating the failure to the agent.
    """

    endpoint: str
    model: str
    api_key: str | None = None
    system_prompt: str = ""
    max_paraphrases: int = 3
    min_token_overlap: float = 0.30
    timeout_sec: float = 30.0
    temperature: float = 0.2

    def rewrite(self, query: str) -> list[str]:
        if not query:
            return []
        try:
            paraphrases = self._call_llm(query)
        except Exception as exc:  # noqa: BLE001 -- soft-fail
            logger.warning("LLMRewriter failed (%s); returning no paraphrases.", exc)
            return []
        filtered = _filter_paraphrases(
            query, paraphrases, min_overlap=self.min_token_overlap
        )
        return filtered[: self.max_paraphrases]

    def _call_llm(self, query: str) -> list[str]:
        import requests

        body = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.system_prompt or _DEFAULT_REWRITE_SYS},
                {"role": "user", "content": query},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.endpoint.rstrip("/") + "/chat/completions"
        resp = requests.post(url, json=body, headers=headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        payload = resp.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ValueError(f"unexpected LLM response shape: {payload!r}") from exc
        parsed = json.loads(content)
        para = parsed.get("paraphrases", [])
        if not isinstance(para, list):
            raise ValueError(f"LLM paraphrases not a list: {para!r}")
        return [str(p).strip() for p in para if str(p).strip()]


@dataclass
class HybridRewriter:
    """Rules first; if room remains, top up with LLM paraphrases."""

    rule_based: RuleBasedRewriter
    llm: LLMRewriter | None = None
    max_paraphrases: int = 3
    min_token_overlap: float = 0.30

    def rewrite(self, query: str) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for p in self.rule_based.rewrite(query):
            if p.lower() in seen:
                continue
            seen.add(p.lower())
            out.append(p)
            if len(out) >= self.max_paraphrases:
                return out
        if self.llm is None:
            return out
        for p in self.llm.rewrite(query):
            if p.lower() in seen:
                continue
            seen.add(p.lower())
            out.append(p)
            if len(out) >= self.max_paraphrases:
                break
        return out


# ---------------------------------------------------------------------------
# HyDE protocol + backend
# ---------------------------------------------------------------------------


class HyDEGeneratorProtocol(Protocol):
    """Generate a single hypothetical answer chunk for ``query``.

    Returns the empty string when generation fails or the model emits
    nothing usable. Callers should treat the empty string as "skip
    HyDE for this query" without raising.
    """

    def generate(self, query: str) -> str:
        ...


@dataclass
class LLMHyDE:
    """LLM-backed HyDE generator with the same OpenAI-compatible client."""

    endpoint: str
    model: str
    api_key: str | None = None
    system_prompt: str = ""
    timeout_sec: float = 30.0
    temperature: float = 0.2
    max_chars: int = 4000

    def generate(self, query: str) -> str:
        if not query:
            return ""
        try:
            chunk = self._call_llm(query)
        except Exception as exc:  # noqa: BLE001 -- soft-fail
            logger.warning("LLMHyDE failed (%s); returning empty chunk.", exc)
            return ""
        cleaned = (chunk or "").strip()
        if len(cleaned) > self.max_chars:
            cleaned = cleaned[: self.max_chars]
        return cleaned

    def _call_llm(self, query: str) -> str:
        import requests

        body = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.system_prompt or _DEFAULT_HYDE_SYS},
                {"role": "user", "content": query},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.endpoint.rstrip("/") + "/chat/completions"
        resp = requests.post(url, json=body, headers=headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        payload = resp.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ValueError(f"unexpected LLM response shape: {payload!r}") from exc
        parsed = json.loads(content)
        chunk = parsed.get("chunk", "")
        if not isinstance(chunk, str):
            raise ValueError(f"LLM HyDE chunk not a string: {chunk!r}")
        return chunk


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def create_query_rewriter(
    kind: str | None,
    *,
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> QueryRewriterProtocol | None:
    """Build a rewriter from kind ∈ {None, "rule_based", "llm", "hybrid"}.

    ``config`` can be passed in directly (tests, programmatic callers);
    otherwise we read from ``configs/kb/query_transform.yaml``.
    """
    if kind in (None, "", "none", "off"):
        return None
    cfg = config if config is not None else load_query_transform_config(config_path)
    defaults = (cfg.get("defaults") or {}) if isinstance(cfg, dict) else {}
    rule_cfg = (cfg.get("rule_based") or {}) if isinstance(cfg, dict) else {}
    llm_cfg = (cfg.get("llm") or {}) if isinstance(cfg, dict) else {}

    max_paraphrases = int(defaults.get("max_queries", 4)) - 1  # excluding the original
    if max_paraphrases < 1:
        max_paraphrases = 1
    min_overlap = float(defaults.get("min_token_overlap", 0.3))

    if kind == "rule_based":
        return RuleBasedRewriter(
            synonym_dict=load_synonym_dict(rule_cfg.get("synonym_dict_path")),
            max_paraphrases=int(
                rule_cfg.get("max_paraphrases_per_query", max_paraphrases)
            ),
            min_token_overlap=min_overlap,
        )
    if kind == "llm":
        return _build_llm_rewriter(llm_cfg, max_paraphrases, min_overlap)
    if kind == "hybrid":
        rule = RuleBasedRewriter(
            synonym_dict=load_synonym_dict(rule_cfg.get("synonym_dict_path")),
            max_paraphrases=max_paraphrases,
            min_token_overlap=min_overlap,
        )
        return HybridRewriter(
            rule_based=rule,
            llm=_build_llm_rewriter(llm_cfg, max_paraphrases, min_overlap),
            max_paraphrases=max_paraphrases,
            min_token_overlap=min_overlap,
        )
    raise ValueError(
        f"Unknown query rewriter kind: {kind!r}. "
        f"Options: None | 'rule_based' | 'llm' | 'hybrid'."
    )


def create_hyde_generator(
    enabled: bool,
    *,
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> HyDEGeneratorProtocol | None:
    """Build an HyDE generator if ``enabled`` is true; ``None`` otherwise."""
    if not enabled:
        return None
    cfg = config if config is not None else load_query_transform_config(config_path)
    llm_cfg = (cfg.get("llm") or {}) if isinstance(cfg, dict) else {}
    return LLMHyDE(
        endpoint=_resolve_endpoint(str(llm_cfg.get("endpoint", "")).strip()),
        model=str(llm_cfg.get("model", "gpt-4o-mini")),
        api_key=_resolve_api_key(llm_cfg.get("api_key_env")),
        system_prompt=str(llm_cfg.get("hyde_system_prompt") or _DEFAULT_HYDE_SYS),
        timeout_sec=float(llm_cfg.get("timeout_sec", 30.0)),
    )


def _build_llm_rewriter(
    llm_cfg: dict[str, Any],
    max_paraphrases: int,
    min_overlap: float,
) -> LLMRewriter:
    return LLMRewriter(
        endpoint=_resolve_endpoint(str(llm_cfg.get("endpoint", "")).strip()),
        model=str(llm_cfg.get("model", "gpt-4o-mini")),
        api_key=_resolve_api_key(llm_cfg.get("api_key_env")),
        system_prompt=str(llm_cfg.get("rewrite_system_prompt") or _DEFAULT_REWRITE_SYS),
        max_paraphrases=max_paraphrases,
        min_token_overlap=min_overlap,
        timeout_sec=float(llm_cfg.get("timeout_sec", 30.0)),
    )


def _resolve_endpoint(raw: str) -> str:
    """Expand ``${VAR:-default}`` shell-style fallbacks in the endpoint."""
    m = re.fullmatch(r"\$\{([A-Z_][A-Z0-9_]*):-([^}]*)\}", raw)
    if m:
        var, fallback = m.group(1), m.group(2)
        return os.environ.get(var, fallback)
    if raw.startswith("$") and raw[1:] in os.environ:
        return os.environ[raw[1:]]
    return raw or "https://api.openai.com/v1"


def _resolve_api_key(env_name: Any) -> str | None:
    if not env_name or not isinstance(env_name, str):
        return None
    return os.environ.get(env_name)


# Built-in fallback prompts (used when the yaml config does not supply
# its own; mirror configs/kb/query_transform.yaml verbatim so behaviour
# is identical whether or not the yaml is present).

_DEFAULT_REWRITE_SYS = (
    "You generate paraphrases of surgical knowledge-need queries for a "
    "research knowledge-base retrieval system. Output JSON exactly: "
    '{"paraphrases": ["...", "...", "..."]}. Each paraphrase must preserve '
    "the original query's intent and procedure scope, use canonical "
    "surgical terminology, introduce no new entities, and be a single "
    "short sentence. Generate 2-3 paraphrases. Do not include the "
    "original query."
)

_DEFAULT_HYDE_SYS = (
    "You generate a single hypothetical answer chunk that would ideally "
    "answer a surgical knowledge-need query in a clinical knowledge "
    'base. Output JSON: {"chunk": "..."}. The chunk must read like a '
    "paragraph from a surgical textbook or guideline, directly address "
    "the query in 4-8 sentences, use canonical surgical terminology, "
    "and contain no preface or self-reference."
)


__all__ = [
    "DEFAULT_QUERY_TRANSFORM_CONFIG",
    "DEFAULT_SYNONYM_DICT_PATH",
    "HyDEGeneratorProtocol",
    "HybridRewriter",
    "LLMHyDE",
    "LLMRewriter",
    "QueryRewriterProtocol",
    "RuleBasedRewriter",
    "create_hyde_generator",
    "create_query_rewriter",
    "load_query_transform_config",
    "load_synonym_dict",
]
