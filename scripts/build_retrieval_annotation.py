#!/usr/bin/env python3
"""Build a human-expert retrieval-quality annotation app from C2 trajectories.

Motivation (NeurIPS rebuttal, reviewer ask "retrieval validation on actual
queries & leakage"): the embedding eval uses synthetic probes; the reviewer
wants expert assessment of the evidence returned for *real* agent queries on
*real* trajectories -- relevance/precision, temporal appropriateness,
answer-support, and a leakage read.

Two separate studies are intended (they must not be conflated):
  * EVIDENCE quality  -- may pool across models and tasks (retrieval return is
                         model-independent given a query). This is the default.
  * QUERY quality     -- must stay single-model (query phrasing is the agent's).

This script pulls (query -> retrieved chunk) pairs from c2 (the real agent:
perceive + retrieve + submit), samples at the PAIR level stratified across
(dataset, task), and emits an HTML app (``index.html`` + ``images/``) an expert
opens in a browser to score each pair. Host the folder (e.g. Netlify Drop) for a
public link; annotators score and Export CSV.

The ``retrieve`` tool returns exactly one chunk per call, so each annotated unit
is one (query, chunk) pair and the headline retrieval metric is precision@1.

Rubric presets (--rubric):
  evidence : Relevance (precision@1), Temporal fit (0-4|N/A), Answer-support,
             Leakage (none/partial/full)          [query shown as context only]
  full     : the evidence dims + Query Relevance, Specificity
  query    : Query Relevance, Specificity
"""

from __future__ import annotations

import argparse
import base64
import collections
import glob
import hashlib
import io
import json
import os
import random
import re
from typing import Any

# Pillow is available after `module load python` (see project imaging note).
try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - surfaced at runtime
    raise SystemExit(
        "Pillow is required. Run `module load python` first "
        "(base python3 has no PIL)."
    ) from exc


# ---------------------------------------------------------------------------
# trajectory parsing helpers
# ---------------------------------------------------------------------------

def _content_parts(msg: dict) -> list:
    c = msg.get("content")
    if isinstance(c, list):
        return c
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return []


def _text_in(msg: dict) -> str:
    return "".join(
        p.get("text", "")
        for p in _content_parts(msg)
        if isinstance(p, dict) and p.get("type") == "text"
    )


def observation_after(traj: list, i: int) -> str | None:
    """The retrieve narrative the agent saw after step ``i``.

    Injected as the final ``Last tool output:`` user message in the next step's
    request, so it pairs 1:1 with step ``i``'s retrieve call. (Images in that
    message are stripped at save time, so we reconstruct frames from disk.)
    """
    if i + 1 >= len(traj):
        return None
    for m in reversed(traj[i + 1].get("raw_request", []) or []):
        if m.get("role") != "user":
            continue
        txt = _text_in(m)
        if txt.startswith("Last tool output:"):
            return txt[len("Last tool output:"):].strip()
    return None


def parse_narrative(narrative: str | None) -> dict:
    """Split a retrieve narrative into label / provenance / score / content."""
    if not narrative:
        return {"label": "", "provenance": "", "score": None, "src": None,
                "content": "", "empty": True}
    if "returned no matching chunk" in narrative:
        return {"label": "NONE", "provenance": "", "score": None, "src": None,
                "content": narrative.strip(), "empty": True}
    m_prov = re.search(r"Result\s+[—-]\s+(.*?);\s*relevance", narrative, re.S)
    m_label = re.search(r"Result\s+[—-]\s+([A-Z]+)", narrative)
    m_score = re.search(r"relevance\s+(\d+(?:\.\d+)?)", narrative)
    m_src = re.search(r"\(source_type=([a-z_]+)\)", narrative)  # actual return
    parts = re.split(r"\nContent:", narrative, maxsplit=1)
    content = parts[1].strip() if len(parts) > 1 else narrative.strip()
    # Truncate the observation wrapper that the env appends after the chunk
    # (frames note + "Available tools: ..." + "Step: N"). These are NOT part of
    # the retrieved item and would leak the condition/step under task-blind.
    for marker in ("The frame(s) above are attached", "\nAvailable tools:",
                   "\nStep:"):
        cut = content.find(marker)
        if cut != -1:
            content = content[:cut]
    content = content.strip()
    prov = ""
    if m_prov:
        prov = m_prov.group(1).strip()
        prov = re.sub(r"^[A-Z]+,\s*", "", prov)  # drop leading label token
    return {
        "label": m_label.group(1) if m_label else "",
        "provenance": prov,
        "score": float(m_score.group(1)) if m_score else None,
        "src": m_src.group(1) if m_src else None,
        "content": content,
        "empty": False,
    }


def _as_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return "" if value is None else str(value)


# ---------------------------------------------------------------------------
# image export (recompress source frames on disk to small JPEGs)
#
# raw_request images are stripped at save time (schema.py redacts base64), so
# every frame is reconstructed from its on-disk source:
#   - input frames    -> the dataset record's media path (under data/)
#   - case_record hit -> the KB chunk's representative frame `url` (under data/)
#   - tutorial_video  -> the KB chunk's sampled frame_ids (repo-relative)
# ---------------------------------------------------------------------------

class ImageStore:
    """disk mode -> ``images/<hash>.jpg`` (relative, for hosting/file://);
    inline mode -> ``data:`` URIs (single self-contained HTML)."""

    def __init__(
        self, out_dir: str, max_dim: int, quality: int, inline: bool = False,
    ) -> None:
        self.dir = os.path.join(out_dir, "images")
        self.inline = inline
        if not inline:
            os.makedirs(self.dir, exist_ok=True)
        self.max_dim = max_dim
        self.quality = quality
        self._cache: dict[str, str | None] = {}
        self.missing = 0

    def add(self, src_path: str) -> str | None:
        if src_path in self._cache:
            return self._cache[src_path]
        val: str | None = None
        try:
            if not os.path.exists(src_path):
                raise FileNotFoundError(src_path)
            img = Image.open(src_path).convert("RGB")
            img.thumbnail((self.max_dim, self.max_dim))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=self.quality)
            data = buf.getvalue()
            if self.inline:
                val = "data:image/jpeg;base64," + base64.b64encode(data).decode()
            else:
                digest = hashlib.sha1(data).hexdigest()[:16]
                val = f"images/{digest}.jpg"
                path = os.path.join(self.dir, f"{digest}.jpg")
                if not os.path.exists(path):
                    with open(path, "wb") as fh:
                        fh.write(data)
        except (OSError, ValueError, IndexError):
            val = None
            self.missing += 1
        self._cache[src_path] = val
        return val

    def add_many(self, paths: list[str], cap: int) -> list[str]:
        out: list[str] = []
        for p in paths[:cap]:
            rel = self.add(p)
            if rel:
                out.append(rel)
        return out


# ---------------------------------------------------------------------------
# source-frame indices (rebuild what retrieve() attached, from disk)
# ---------------------------------------------------------------------------

DATA_ROOT = "data"
_VARIANT_SUFFIXES = ("_debug", "_old", "_prev", "_downsample", "_hard", "_new")


def _vid_from_path(p: str) -> str | None:
    """Video id = the frame file's parent directory (matches KB provenance)."""
    p = str(p or "")
    if "/" not in p:
        return None
    return os.path.basename(os.path.dirname(p)) or None


def build_input_index(task_ids: set[str]) -> dict[str, list[str]]:
    """task_id -> [media image paths]. Canonical test files win over variants."""
    files = sorted(
        glob.glob(os.path.join(DATA_ROOT, "*", "test", "*.jsonl"))
        + glob.glob(os.path.join(DATA_ROOT, "hardset", "*.jsonl")),
        key=lambda f: any(os.path.basename(f)[:-6].endswith(s)
                          for s in _VARIANT_SUFFIXES),  # canonical (False) first
    )
    out: dict[str, list[str]] = {}
    for f in files:
        try:
            fh = open(f)
        except OSError:
            continue
        with fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = d.get("id")
                if tid in task_ids and tid not in out:
                    out[tid] = [
                        m["path"] for m in (d.get("media") or [])
                        if m.get("kind") == "image" and m.get("path")
                    ]
    return out


def _load_chunks(pattern: str) -> list[dict]:
    rows: list[dict] = []
    for f in glob.glob(pattern):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def build_case_index() -> dict:
    """(dataset, task, video_id) -> [(start, end, url)] for tolerant matching."""
    idx: dict = collections.defaultdict(list)
    for c in _load_chunks("raw_data/knowledge_base/chunks/case_record/*.jsonl"):
        vid = _vid_from_path(c.get("url", ""))
        idx[(c.get("dataset"), c.get("task"), vid)].append(
            (float(c["start_sec"]), float(c["end_sec"]), c["url"])
        )
    return idx


def build_tutorial_index() -> dict:
    """video_id -> [(start, end, [frame_ids])] for tolerant matching."""
    idx: dict = collections.defaultdict(list)
    for c in _load_chunks("raw_data/knowledge_base/chunks/tutorial_video/*.jsonl"):
        fids = c.get("frame_ids") or []
        vid = _vid_from_path(fids[0]) if fids else None
        idx[vid].append((float(c["start_sec"]), float(c["end_sec"]), fids))
    return idx


def _nearest(cands: list, s: float, e: float, tol: float = 2.0):
    best = None
    best_d = 2 * tol + 1.0
    for cand in cands:
        d = abs(cand[0] - s) + abs(cand[1] - e)
        if d < best_d:
            best_d, best = d, cand
    return best if best_d <= 2 * tol else None


_CASE_PROV = re.compile(
    r"\(([^,]+),\s*([^)]+)\),\s*video\s+(\S+),\s*"
    r"(?:interval\s+([\d.]+)-([\d.]+)s|frame at\s+([\d.]+)s)"
)
_TV_PROV = re.compile(r'tutorial video "([^"]+)".*?time range\s+([\d.]+)-([\d.]+)s')


def resolve_retrieved_frames(
    source_type: str, provenance: str, case_idx: dict, tv_idx: dict,
) -> list[str]:
    """Rebuild the on-disk frame paths that retrieve() attached for a hit."""
    if source_type == "case_record":
        m = _CASE_PROV.search(provenance or "")
        if not m:
            return []
        ds, task, vid, s0, e0, f0 = m.groups()
        s = float(s0 if s0 is not None else f0)
        e = float(e0 if e0 is not None else f0)
        cand = _nearest(case_idx.get((ds.strip(), task.strip(), vid), []), s, e)
        return [os.path.join(DATA_ROOT, cand[2])] if cand else []
    if source_type == "tutorial_video":
        m = _TV_PROV.search(provenance or "")
        if not m:
            return []
        label, s0, e0 = m.groups()
        cand = _nearest(tv_idx.get(label.split("/")[-1], []),
                        float(s0), float(e0))
        if not cand:
            return []
        fids = cand[2]
        if len(fids) > 4:  # mirror the pipeline's uniform subsample to 4
            step = (len(fids) - 1) / 3.0
            fids = [fids[round(i * step)] for i in range(4)]
        return list(fids)
    return []  # textbook / guideline are text-only


# ---------------------------------------------------------------------------
# model enumeration + pair-level stratified sampling (multi-model)
# ---------------------------------------------------------------------------

_DS_RE = re.compile(
    r"_(cholec80-CVS|cholec80|cataract-101|cataracts|cholect50|autolaparo|"
    r"grasp|heichole|heico|multibypass140|pitvis)_test\.jsonl$"
)
_BAD_MODEL = (".bak", "partial", "usage")


def model_of(path: str) -> str:
    return _DS_RE.sub("", os.path.basename(path))


def enumerate_pairs(results_dir: str, models: set[str] | None,
                    sources: set[str] | None) -> list[dict]:
    """Lightweight (query->chunk) descriptors across all requested models.

    ``sources`` restricts to those retrieve source_types (e.g. drop
    tutorial_video). A successful retrieve is hard-restricted to its requested
    source, so filtering on the request param is equivalent to filtering on the
    returned item's source.
    """
    descs: list[dict] = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*_test.jsonl"))):
        model = model_of(f)
        if any(b in model for b in _BAD_MODEL):
            continue
        if models and model not in models:
            continue
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                md = d.get("metadata", {}) or {}
                for i, s in enumerate(d.get("trajectory", []) or []):
                    act = s.get("action") or {}
                    src = (act.get("params") or {}).get("source_type")
                    # Only successful retrieve calls returned a real chunk.
                    # Failed calls (near-dup rejected, budget exhausted, ...)
                    # produce no new observation, so their "last tool output"
                    # is a stale earlier narrative -> never a valid pair.
                    if (act.get("action") == "retrieve"
                            and s.get("tool_success") is True
                            and (not sources or src in sources)):
                        descs.append({
                            "model": model, "file": f,
                            "task_id": d.get("task_id"), "idx": d.get("idx"),
                            "dataset": md.get("dataset"), "task": md.get("task"),
                            "step": i,
                            "source_type": (act.get("params") or {}).get(
                                "source_type"),
                        })
    return descs


def stratified_alloc(sizes: dict, n: int) -> dict:
    """Allocate ~n items across strata: >=2 each, extras to larger strata."""
    keys = sorted(sizes)
    s = len(keys)
    if s == 0:
        return {}
    base = min(2, max(1, n // max(1, s)))
    alloc = {k: min(base, sizes[k]) for k in keys}
    order = sorted(keys, key=lambda k: (-sizes[k], k))
    while sum(alloc.values()) < n:
        progressed = False
        for k in order:
            if sum(alloc.values()) >= n:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                progressed = True
        if not progressed:
            break
    return alloc


def sample_pairs(descs: list[dict], n: int, seed: int) -> tuple[list[dict], dict]:
    strata: dict = collections.defaultdict(list)
    for x in descs:
        strata[(x["dataset"], x["task"])].append(x)
    sizes = {k: len(v) for k, v in strata.items()}
    alloc = stratified_alloc(sizes, n)
    rng = random.Random(seed)
    out: list[dict] = []
    for k in sorted(strata):
        take = min(alloc.get(k, 0), len(strata[k]))
        if take > 0:
            out.extend(rng.sample(strata[k], take))
    rng.shuffle(out)  # interleave strata/models so the annotator isn't anchored
    return out, {f"{k[0]}/{k[1]}": alloc.get(k, 0) for k in sorted(strata)}


# ---------------------------------------------------------------------------
# pair construction (reconstruct only the sampled pairs)
# ---------------------------------------------------------------------------

def make_task_card(d: dict, store: ImageStore, input_idx: dict,
                   model: str, blind: bool = False) -> dict:
    md = d.get("metadata", {}) or {}
    reward = d.get("reward")
    # In a task-blind study the input frame is hidden, so don't reconstruct or
    # deploy it at all (avoids orphan task frames sitting in the hosted folder).
    input_paths = [] if blind else [
        os.path.join(DATA_ROOT, p)
        for p in input_idx.get(d.get("task_id", ""), [])
    ]
    return {
        "task_id": d.get("task_id", ""),
        "model": model,
        "dataset": md.get("dataset", ""),
        "task": md.get("task", ""),
        "task_level": md.get("task_level", ""),
        "surgery_type": md.get("surgery_type", ""),
        "phase_hint": md.get("phase_hint", ""),
        "video_id": md.get("video_id", ""),
        "frame_id": _as_text(md.get("frame_id", "")),
        "ground_truth": _as_text(md.get("ground_truth")),
        "prediction": _as_text(md.get("prediction")),
        "reward": reward,
        "correct": bool(reward is not None and float(reward) >= 0.999),
        "input_images": store.add_many(input_paths, cap=6),
    }


def make_pair(d: dict, step_i: int, task_card: dict, store: ImageStore,
              case_idx: dict, tv_idx: dict) -> dict:
    traj = d.get("trajectory", []) or []
    params = (traj[step_i].get("action") or {}).get("params", {}) or {}
    parsed = parse_narrative(observation_after(traj, step_i))
    # Trust the returned narrative's own source over the agent's request
    # (defensive against any residual pairing drift).
    source_type = parsed["src"] or params.get("source_type", "")
    pair = dict(task_card)
    pair.update({
        "pair_id": f"{task_card['task_id']}#{task_card['model']}#c{step_i}",
        "step": step_i,
        "query": params.get("query", ""),
        "knowledge_type": params.get("knowledge_type", ""),
        "source_type": source_type,
        "knowledge_source": source_type,
        "ev_label": parsed["label"],
        "ev_provenance": parsed["provenance"],
        "ev_score": parsed["score"],
        "ev_content": parsed["content"],
        "ev_empty": parsed["empty"],
        "retrieved_images": store.add_many(
            resolve_retrieved_frames(source_type, parsed["provenance"],
                                     case_idx, tv_idx), cap=4),
    })
    return pair


def reconstruct(sampled: list[dict], store: ImageStore, input_idx: dict,
                case_idx: dict, tv_idx: dict, blind: bool = False) -> list[dict]:
    by_file: dict = collections.defaultdict(list)
    for x in sampled:
        by_file[x["file"]].append(x)
    built: dict[int, dict] = {}
    for f, xs in by_file.items():
        want: dict = collections.defaultdict(list)
        for x in xs:
            want[(x["task_id"], x["idx"])].append(x)
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                key = (d.get("task_id"), d.get("idx"))
                if key not in want:
                    continue
                tc = make_task_card(d, store, input_idx,
                                    want[key][0]["model"], blind=blind)
                for x in want[key]:
                    built[id(x)] = make_pair(
                        d, x["step"], tc, store, case_idx, tv_idx)
    return [built[id(x)] for x in sampled if id(x) in built]


# ---------------------------------------------------------------------------
# task-blind projection: what the annotator's page is allowed to see
# ---------------------------------------------------------------------------

def _strip_task_provenance(prov: str, source_type: str) -> str:
    # case_record provenance names "(dataset, task)" -> drop it (task leak).
    if source_type == "case_record":
        return re.sub(r"\s*\([^)]*\)", "", prov, count=1).strip()
    return prov


def _strip_breadcrumb(text: str) -> str:
    # leading "case_record > cholect50" etc. names the dataset -> drop it.
    return re.sub(
        r"^(case_record|tutorial_video|textbook|guideline)\s*>\s*\S+\s*", "", text)


def project_for_html(p: dict, blind: bool) -> dict:
    """Fields the hosted page embeds. Blind = query + source + item only."""
    if not blind:
        return p
    return {
        "pair_id": p["pair_id"],
        "query": p["query"],
        "knowledge_source": p["knowledge_source"],
        "ev_label": p["ev_label"],
        "ev_provenance": _strip_task_provenance(p["ev_provenance"],
                                                p["source_type"]),
        "ev_content": _strip_breadcrumb(p["ev_content"]),
        "ev_empty": p["ev_empty"],
        "retrieved_images": p["retrieved_images"],
    }


# ---------------------------------------------------------------------------
# rubric presets
# ---------------------------------------------------------------------------

QUERY_DIMS = [
    {"group": "Query", "id": "q_relevance", "label": "Relevance", "max": 4,
     "hint": "Does the query target knowledge actually needed for THIS instance?",
     "anchors": ["off-topic", "", "loosely related", "", "precisely on-target"],
     "desc": "Does the agent's query target knowledge actually needed for THIS "
             "instance? / 该 query 是否针对本条实例真正需要的知识。",
     "levels": [
         {"v": 4, "t": "Precisely targets the needed knowledge. / 精准命中所需知识"},
         {"v": 3, "t": "Mostly on-target. / 基本对路"},
         {"v": 2, "t": "Loosely related. / 松散相关"},
         {"v": 1, "t": "Mostly off-topic. / 大体跑偏"},
         {"v": 0, "t": "Off-topic. / 离题"},
     ]},
    {"group": "Query", "id": "q_specificity", "label": "Specificity", "max": 4,
     "hint": "Precise, answerable knowledge need vs vague / keyword dump?",
     "anchors": ["vague dump", "", "some", "", "precise & well-formed"],
     "desc": "Is it a precise, answerable knowledge need vs a vague or "
             "keyword-dump query? / 是否为精确可回答的知识需求,而非含糊/关键词堆砌。",
     "levels": [
         {"v": 4, "t": "Precise & well-formed. / 精确且规范"},
         {"v": 3, "t": "Fairly specific. / 较具体"},
         {"v": 2, "t": "Somewhat vague. / 略含糊"},
         {"v": 1, "t": "Vague. / 含糊"},
         {"v": 0, "t": "Keyword dump / not a knowledge need. / 关键词堆砌,非知识需求"},
     ]},
]
EVIDENCE_DIMS = [
    {"group": "Evidence", "id": "e_relevance", "label": "Relevance (precision@1)",
     "max": 4,
     "hint": "Is the returned chunk topically on-target for the agent's query?",
     "anchors": ["unrelated", "", "partial", "", "directly answers"],
     "desc": "Is the returned chunk on-topic for the agent's QUERY? Judge the "
             "topical match to the query (not to the final answer). / "
             "返回的证据与 agent 检索 query 的主题相关性(不是与最终答案)。",
     "levels": [
         {"v": 4, "t": "Directly answers the query's knowledge need. / 直接回应 query 的知识需求"},
         {"v": 3, "t": "Mostly relevant, minor gaps. / 基本相关,略有欠缺"},
         {"v": 2, "t": "Partially relevant; right area, misses the specific need. / 部分相关,主题沾边但没答到点上"},
         {"v": 1, "t": "Tangential; same broad area only. / 仅泛泛沾边"},
         {"v": 0, "t": "Unrelated to the query. / 与 query 无关"},
     ]},
    {"group": "Evidence", "id": "e_temporal", "label": "Temporal fit", "max": 4,
     "na": True,
     "hint": "Appropriate to the case's phase/temporal context? "
             "N/A for timeless definitions.",
     "anchors": ["anachronistic", "", "plausible", "", "phase-appropriate"],
     "desc": "Is the evidence appropriate to this case's surgical phase / "
             "temporal moment? Flags anachronistic evidence. Use N/A for "
             "timeless content (a definition or criterion with no temporal "
             "aspect). / 证据是否契合当前病例的手术阶段/时间点;无时序属性"
             "(纯定义/标准)选 N/A。",
     "levels": [
         {"v": 4, "t": "Phase/timing fully appropriate. / 阶段/时序完全贴合"},
         {"v": 3, "t": "Appropriate, minor mismatch. / 基本贴合,略有偏差"},
         {"v": 2, "t": "Plausible but not clearly aligned. / 说得过去但不明确"},
         {"v": 1, "t": "Weak temporal alignment. / 时序契合较弱"},
         {"v": 0, "t": "Anachronistic / wrong phase. / 时序错位、阶段错误"},
         {"v": "N/A", "t": "Timeless content — no temporal aspect (e.g. a definition). / 无时序属性(如定义)"},
     ]},
    {"group": "Evidence", "id": "e_support", "label": "Answer-support", "max": 4,
     "hint": "Does the chunk contain info that supports the correct answer "
             "(GT shown)?",
     "anchors": ["none/misleading", "", "tangential", "", "directly supports"],
     "desc": "Does the chunk contain information that helps reach the CORRECT "
             "answer (ground truth is shown)? Judge against the GT, independent "
             "of whether the agent actually answered correctly. / 证据是否含有"
             "支撑正确答案(GT)的信息;对着 GT 判,与 agent 答对与否无关。",
     "levels": [
         {"v": 4, "t": "Directly supports the correct answer (key fact/criterion/example). / 直接支撑正确答案"},
         {"v": 3, "t": "Substantially supports; most of what's needed. / 大部分支撑"},
         {"v": 2, "t": "Partially supports; a useful hint but incomplete. / 部分支撑,有帮助但不全"},
         {"v": 1, "t": "Marginal; only faintly related to the answer. / 边缘相关"},
         {"v": 0, "t": "No support, or misleading (points away from the answer). / 无支撑或误导"},
     ]},
    {"group": "Evidence", "id": "leakage", "label": "Leakage", "max": 2,
     "kind": "leak",
     "hint": "Does it hand over the label (same-dataset clip) vs give "
             "transferable knowledge?",
     "anchors": ["none", "partial", "full"],
     "desc": "Transferable knowledge vs handing over the label: does the "
             "evidence essentially reveal the ground-truth label rather than "
             "provide generalizable knowledge? / 证据是给可迁移知识,还是基本把 "
             "GT 标签递出来。",
     "levels": [
         {"v": "none", "t": "General/transferable knowledge (definition, criterion, technique); no label given away. / 一般性、可迁移知识,不泄漏标签"},
         {"v": "partial", "t": "Strongly hints at the specific label (e.g. a close labeled example that narrows it down). / 强烈暗示具体标签"},
         {"v": "full", "t": "Essentially reveals the GT label (e.g. a same-dataset annotated clip whose label is the answer). / 基本等于给出 GT 标签"},
     ]},
]
# Rubric B — Backend Fidelity (task-blind). Annotator sees only query +
# knowledge_source + retrieved item; scores B1/B2/B3. The backend grade G0-G3
# is derived deterministically in analysis, not annotated here.
BACKEND_DIMS = [
    {"group": "Backend fidelity", "id": "b1", "label": "B1 · Topical match",
     "max": 2,
     "hint": "Is the item about the entity/concept/procedure the query asks about?",
     "anchors": ["off-topic", "partial", "directly on-topic"],
     "desc": "Is the item about the entity / concept / procedure the query "
             "asks about?",
     "levels": [
         {"v": 2, "t": "Directly on-topic"},
         {"v": 1, "t": "Partially — shares the entity or procedure but a "
                       "different aspect"},
         {"v": 0, "t": "Off-topic"},
     ]},
    {"group": "Backend fidelity", "id": "b2", "label": "B2 · Constraint compliance",
     "max": 1, "na": True,
     "hint": "If the query specifies a procedure, anatomical target, phase or "
             "temporal context, does the item respect it?",
     "anchors": ["violated", "respected"],
     "desc": "If the query specifies a procedure, anatomical target, phase or "
             "temporal context, does the item respect it?",
     "levels": [
         {"v": 1, "t": "Respected"},
         {"v": 0, "t": "Violated"},
         {"v": "NA", "t": "Query specifies no such constraint"},
     ]},
    {"group": "Backend fidelity", "id": "b3",
     "label": "B3 · Information-need coverage", "max": 2,
     "hint": "Does the item contain the information the query requests?",
     "anchors": ["does not cover", "partially covers", "direct answer"],
     "desc": "Does the item contain the information the query requests?",
     "levels": [
         {"v": 2, "t": "Contains a direct answer to the query"},
         {"v": 1, "t": "Partially covers it"},
         {"v": 0, "t": "Does not cover it"},
     ]},
]

# Backend grade — deterministic aggregation of B1/B2/B3 (computed, not scored).
GRADE_NOTE = [
    "G0 Irrelevant — B1 = 0",
    "G1 Marginal — B1 ≥ 1 but B3 = 0, or B2 = 0",
    "G2 Relevant — B3 = 1, B2 ≠ 0",
    "G3 Direct — B3 = 2, B2 ≠ 0",
]

RUBRICS = {
    "backend": BACKEND_DIMS,
    "evidence": EVIDENCE_DIMS,
    "full": QUERY_DIMS + EVIDENCE_DIMS,
    "query": QUERY_DIMS,
}
BLIND_RUBRICS = {"backend"}  # hide task / episode / case metadata from the page


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results/v0/c2")
    ap.add_argument("--models", default="all",
                    help="'all' (default) or comma-separated model keys "
                         "(filename prefixes, e.g. qwen3_vl_32b_instruct).")
    ap.add_argument("--sources", default="textbook,guideline,case_record",
                    help="comma-separated retrieve source_types to include "
                         "(default drops tutorial_video). Use 'all' for all four.")
    ap.add_argument("--rubric", choices=list(RUBRICS), default="backend")
    ap.add_argument("--n", type=int, default=50, help="target PAIR count")
    ap.add_argument("--seed", type=int, default=20260725)
    ap.add_argument("--out", default="data/retrieval_eval_50")
    ap.add_argument("--max-dim", type=int, default=640)
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--inline", action="store_true",
                    help="embed frames as data: URIs -> one self-contained HTML.")
    args = ap.parse_args()

    models = None if args.models == "all" else {
        m.strip() for m in args.models.split(",") if m.strip()
    }
    sources = None if args.sources == "all" else {
        s.strip() for s in args.sources.split(",") if s.strip()
    }
    print(f"Enumerating retrieve pairs in {args.results_dir} "
          f"(models={args.models}, sources={args.sources})...")
    descs = enumerate_pairs(args.results_dir, models, sources)
    n_models = len({x["model"] for x in descs})
    print(f"  {len(descs)} candidate pairs across {n_models} models, "
          f"{len({(x['dataset'], x['task']) for x in descs})} (dataset,task) strata")

    sampled, alloc = sample_pairs(descs, args.n, args.seed)
    print(f"  sampled {len(sampled)} pairs "
          f"({len({x['model'] for x in sampled})} models represented)")

    os.makedirs(args.out, exist_ok=True)
    store = ImageStore(
        args.out,
        max_dim=460 if args.inline else args.max_dim,
        quality=72 if args.inline else args.jpeg_quality,
        inline=args.inline,
    )
    blind = args.rubric in BLIND_RUBRICS
    task_ids = {x["task_id"] for x in sampled}
    print("Building source-frame indices...")
    input_idx = {} if blind else build_input_index(task_ids)
    case_idx = build_case_index()
    tv_idx = build_tutorial_index()

    pairs = reconstruct(sampled, store, input_idx, case_idx, tv_idx, blind=blind)

    n_visual = sum(1 for p in pairs if p["source_type"] in
                   ("case_record", "tutorial_video"))
    n_no_ev = sum(1 for p in pairs if p["source_type"] in
                  ("case_record", "tutorial_video") and not p["retrieved_images"])
    print(f"\n{len(pairs)} pairs built")
    print(f"  source mix: "
          f"{dict(collections.Counter(p['source_type'] for p in pairs))}")
    print(f"  model mix:  "
          f"{dict(collections.Counter(p['model'] for p in pairs))}")
    print(f"  pairs missing input frame:      "
          f"{sum(1 for p in pairs if not p['input_images'])}")
    print(f"  visual hits missing ret. frame: {n_no_ev}/{n_visual}")
    print(f"  unreadable source images:       {store.missing}")

    scope_note = {
        "backend": "Task-blind. You see only the query, its knowledge source, "
                   "and the retrieved item. Judge the item against the QUERY "
                   "alone — the downstream task and case are hidden by design.",
        "evidence": "Score the RETRIEVED EVIDENCE only. The query is shown as "
                    "context (what the agent asked); do not score the query.",
        "query": "Score the QUERY only (the agent's knowledge request).",
        "full": "Score both the agent's query and the retrieved evidence.",
    }[args.rubric]
    manifest = {
        "results_dir": args.results_dir,
        "condition": os.path.basename(args.results_dir.rstrip("/")),
        "rubric": args.rubric,
        "blind": blind,
        "scope_note": scope_note,
        "grade_note": GRADE_NOTE if args.rubric == "backend" else [],
        "models": args.models,
        "n_models": len({p["model"] for p in pairs}),
        "seed": args.seed,
        "n_pairs": len(pairs),
        "strata": alloc,
        "pairs": pairs,  # FULL metadata; kept local for analysis (not deployed)
    }
    # pairs.json holds full metadata for joining CSVs -> metrics. Do NOT deploy
    # it with a blind study (it would reveal task/GT). Keep it out of the zip.
    if not args.inline:
        with open(os.path.join(args.out, "pairs.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)
        # per-line copy (repo dataset convention); full fields, for analysis.
        with open(os.path.join(args.out, "pairs.jsonl"), "w") as fh:
            for p in pairs:
                fh.write(json.dumps(p) + "\n")

    html_pairs = [project_for_html(p, blind) for p in pairs]
    with open(os.path.join(args.out, "index.html"), "w") as fh:
        fh.write(render_html(manifest, RUBRICS[args.rubric], html_pairs))
    print(f"\nWrote {args.out}/index.html  ({len(pairs)} pairs, "
          f"{len(store._cache)} unique frames, rubric={args.rubric}, "
          f"blind={blind})")
    if blind:
        print("  NOTE: task-blind — pairs.json (full metadata) is NOT deployed; "
              "keep it local and join CSVs by pair_id.")
    print(f"Open:  file://{os.path.abspath(args.out)}/index.html")


def render_html(manifest: dict, dims: list, html_pairs: list) -> str:
    meta = {k: manifest[k] for k in
            ("condition", "rubric", "blind", "scope_note", "grade_note",
             "n_models", "seed", "n_pairs")}
    return (_HTML_TEMPLATE
            .replace("/*__DATA__*/", json.dumps(html_pairs))
            .replace("/*__META__*/", json.dumps(meta))
            .replace("/*__DIMS__*/", json.dumps(dims)))


# ---------------------------------------------------------------------------
# HTML app
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retrieval Item Annotation</title>
<style>
  :root {
    /* light clinical: cool-white grounds + deep surgical teal accent. */
    --bg:#f4f7f8; --panel:#ffffff; --card:#ffffff; --line:#dde5e8;
    --fg:#17262c; --muted:#5c6b72; --accent:#0e7c88; --accent-ink:#ffffff;
    --good:#1f9d6b; --bad:#c0483d; --warn:#a9741a; --codebg:#f1f5f6;
  }
  * { box-sizing:border-box; }
  button:focus-visible, .note:focus-visible, input:focus-visible {
    outline:2px solid var(--accent); outline-offset:2px; }
  .prog, .barwrap, .badge { font-variant-numeric:tabular-nums; }
  @media (prefers-reduced-motion: reduce){ * { transition:none !important; } }
  body { margin:0; font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
         background:var(--bg); color:var(--fg); }
  header { position:sticky; top:0; z-index:10; background:var(--panel);
           border-bottom:1px solid var(--line); padding:10px 16px;
           display:flex; gap:14px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:15px; margin:0; font-weight:600; }
  header .sp { flex:1; }
  input, button, select { font:inherit; color:var(--fg); }
  input[type=text] { background:var(--card); border:1px solid var(--line);
                     border-radius:6px; padding:5px 8px; }
  button { background:var(--card); border:1px solid var(--line); border-radius:6px;
           padding:6px 12px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  .prog { font-size:12px; color:var(--muted); }
  .barwrap { width:160px; height:6px; background:var(--card); border-radius:3px; overflow:hidden; }
  .bar { height:100%; background:var(--good); width:0%; transition:width .2s; }
  main { max-width:1180px; margin:0 auto; padding:16px; display:grid;
         grid-template-columns:1fr 340px; gap:16px; align-items:start; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px;
          padding:16px 18px; margin-bottom:14px; box-shadow:0 1px 2px rgba(16,40,48,.05); }
  .card h2 { font-size:11px; text-transform:uppercase; letter-spacing:.08em;
             color:var(--muted); margin:0 0 10px; }
  .tags { display:flex; gap:6px; flex-wrap:wrap; margin:2px 0 8px; }
  .tag { font-size:12px; background:#eef3f4; border:1px solid var(--line);
         border-radius:20px; padding:3px 11px; color:var(--muted); }
  .tag.k { color:var(--accent); border-color:#bfe0e3; background:#e9f5f6; font-weight:600; }
  .kv { display:flex; gap:8px; margin:3px 0; font-size:13px; }
  .kv b { color:var(--muted); font-weight:500; min-width:96px; }
  .badge { display:inline-block; padding:1px 8px; border-radius:5px; font-size:12px; font-weight:600; }
  .badge.ok { background:#e2f4ec; color:#137a52; }
  .badge.no { background:#fbe9e7; color:#b03a2f; }
  .query { font-size:17px; line-height:1.5; font-weight:500; }
  .content { white-space:pre-wrap; font-size:13.5px; background:var(--codebg);
             border:1px solid var(--line); border-radius:8px; padding:11px 13px;
             max-height:320px; overflow:auto; }
  .prov { font-size:12px; color:var(--muted); margin-bottom:8px; }
  .gallery { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
  .gallery img { height:160px; border-radius:8px; border:1px solid var(--line);
                 cursor:zoom-in; background:#0b0f11; }
  .empty { color:var(--warn); font-style:italic; }
  .scopebar { background:#e7f4f5; border:1px solid #bfe0e3; color:#0c5f68;
              border-radius:8px; padding:9px 13px; font-size:13px; margin-bottom:14px; }
  .rubric { position:sticky; top:64px; }
  .dim { margin-bottom:14px; }
  .dim .lab { display:flex; justify-content:space-between; font-size:13px; margin-bottom:5px; }
  .dim .lab .req { color:var(--bad); }
  .dim .hint { font-size:11px; color:var(--muted); margin-bottom:6px; }
  .opts { display:flex; gap:5px; flex-wrap:wrap; }
  .opts button { padding:5px 0; flex:1; min-width:34px; text-align:center; }
  .opts button.on { background:var(--accent); border-color:var(--accent);
                    color:var(--accent-ink); font-weight:600; }
  .opts.leak button.on { background:var(--warn); border-color:var(--warn); color:#1a1206; }
  .note { width:100%; min-height:54px; background:var(--codebg); color:var(--fg);
          border:1px solid var(--line); border-radius:8px; padding:8px; resize:vertical; font:inherit; }
  .nav { display:flex; gap:8px; margin-top:8px; }
  .nav button { flex:1; }
  .done-dot { width:9px; height:9px; border-radius:50%; background:var(--bad);
              display:inline-block; margin-left:6px; }
  .done-dot.done { background:var(--good); }
  .hidesc { font-size:12px; color:var(--muted); }
  .lightbox { position:fixed; inset:0; background:rgba(0,0,0,.92); display:none;
              align-items:center; justify-content:center; z-index:100; cursor:zoom-out; }
  .lightbox img { max-width:94vw; max-height:94vh; }
  .scopebar a { color:var(--accent); text-decoration:none; white-space:nowrap; }
  .guide-ov { position:fixed; inset:0; background:rgba(0,0,0,.6); display:none;
              align-items:flex-start; justify-content:center; z-index:200;
              overflow:auto; padding:40px 16px; }
  .guide-box { background:var(--card); border:1px solid var(--line); border-radius:12px;
               max-width:780px; width:100%; padding:20px 24px; }
  .guide-head { display:flex; justify-content:space-between; align-items:center;
                margin-bottom:6px; }
  .guide-head h2 { margin:0; font-size:16px; text-transform:none; letter-spacing:0;
                   color:var(--fg); }
  .guide-head button { padding:4px 10px; }
  .gdim { border-top:1px solid var(--line); padding:14px 0; }
  .gdim h3 { margin:0 0 5px; font-size:14px; color:var(--accent); }
  .gdim .gdesc { font-size:12.5px; color:var(--muted); margin-bottom:9px; line-height:1.5; }
  .gdim table { width:100%; border-collapse:collapse; font-size:13px; }
  .gdim td { padding:5px 8px; vertical-align:top; border-top:1px solid var(--line); }
  .gdim td.lv { width:70px; font-weight:600; color:var(--fg);
                font-variant-numeric:tabular-nums; white-space:nowrap; }
  @media (max-width:900px){ main{grid-template-columns:1fr;} .rubric{position:static;} }
</style>
</head>
<body>
<header>
  <h1>Retrieval Item Annotation</h1>
  <span class="hidesc" id="metaline"></span>
  <span class="sp"></span>
  <label class="hidesc">Annotator <input type="text" id="who" placeholder="your name" size="12"></label>
  <div class="barwrap"><div class="bar" id="bar"></div></div>
  <span class="prog" id="prog">0 / 0</span>
  <button id="guideBtn">📖 Scoring guide</button>
  <button id="exportCsv">Export CSV</button>
  <button id="exportJson">Export JSON</button>
</header>

<div class="guide-ov" id="guideOv">
  <div class="guide-box">
    <div class="guide-head"><h2>Scoring guide</h2><button id="guideClose">✕ Close</button></div>
    <div id="guideBody"></div>
  </div>
</div>

<main>
  <section id="left">
    <div class="scopebar" id="scopebar"></div>
    <div id="cards"></div>
  </section>

  <aside class="rubric">
    <div class="card">
      <h2>Score this pair <span class="done-dot" id="dot"></span></h2>
      <div id="rubric"></div>
      <div class="dim">
        <div class="lab"><span>Notes (optional)</span></div>
        <textarea class="note" id="note" placeholder="e.g. off-topic; violates the stated procedure; only partial coverage"></textarea>
      </div>
      <div class="nav">
        <button id="prev">&larr; Prev</button>
        <button id="next">Next &rarr;</button>
      </div>
      <div class="hidesc" style="margin-top:8px">Autosaved in your browser. Arrow keys navigate. Export CSV when done.</div>
    </div>
  </aside>
</main>

<div class="lightbox" id="lb"><img id="lbimg" src="" alt=""></div>

<script>
const DATA = /*__DATA__*/;
const META = /*__META__*/;
const DIMS = /*__DIMS__*/;
const REQUIRED = DIMS.map(d=>d.id);

let idx = 0, ann = {};
function storeKey(){ return "retr_evid_annot::" + (document.getElementById("who").value||"anon"); }
function load(){ try { ann = JSON.parse(localStorage.getItem(storeKey())||"{}"); } catch(e){ ann={}; } }
function save(){ localStorage.setItem(storeKey(), JSON.stringify(ann)); }
function rec(pid){ if(!ann[pid]) ann[pid]={}; return ann[pid]; }
function isDone(pid){ const r=ann[pid]||{}; return REQUIRED.every(k=>r[k]!==undefined&&r[k]!==null); }
function esc(s){ return String(s==null?"":s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }

function gallery(paths, alt, caption){
  if(!paths||!paths.length) return "";
  const cap = caption ? `<div class="hidesc" style="margin-top:8px">${caption}</div>` : "";
  return cap + '<div class="gallery">' + paths.map(p=>
    `<img loading="lazy" src="${esc(p)}" alt="${esc(alt)}" onclick="zoom('${esc(p)}')">`).join("") + '</div>';
}

function renderCards(p){
  let html = "";

  // Optional task context — only when the study is NOT task-blind.
  if(!META.blind && p.dataset){
    const rw = (p.reward==null) ? "" :
      `<span class="badge ${p.correct?'ok':'no'}">reward ${p.reward}</span>`;
    html += `<div class="card"><h2>Task (context)</h2>`+
      `<div class="tags"><span class="tag">${esc(p.dataset)}</span>`+
      `<span class="tag">${esc(p.task)}</span>`+
      (p.phase_hint?`<span class="tag">phase: ${esc(p.phase_hint)}</span>`:"")+`</div>`+
      `<div class="kv"><b>ground truth</b><span>${esc(p.ground_truth)}</span></div>`+
      `<div class="kv"><b>agent answer</b><span>${esc(p.prediction)} ${rw}</span></div>`+
      gallery(p.input_images, "input frame", "Input frame(s) the agent saw")+`</div>`;
  }

  // Query + its knowledge source.
  html += `<div class="card"><h2>Query</h2>`+
    `<div class="query">${esc(p.query)}</div>`+
    `<div class="tags" style="margin-top:10px">`+
    `<span class="tag k">knowledge source: ${esc(p.knowledge_source)}</span></div></div>`;

  // The retrieved item.
  html += `<div class="card"><h2>Retrieved item</h2>`;
  if(p.ev_empty){
    html += `<div class="empty">No matching item returned.</div>`+
            `<div class="content" style="margin-top:8px">${esc(p.ev_content)}</div>`;
  } else {
    html += (p.ev_provenance?`<div class="prov">`+
             (p.ev_label?`<b>${esc(p.ev_label)}</b> &middot; `:"")+`${esc(p.ev_provenance)}</div>`:"")+
            `<div class="content">${esc(p.ev_content)}</div>`+
            gallery(p.retrieved_images, "retrieved frame",
                    p.retrieved_images.length ? "Frame(s) attached to this item" : "");
  }
  html += `</div>`;
  document.getElementById("cards").innerHTML = html;
}

function renderRubric(p){
  const r = rec(p.pair_id);
  let html = "", lastGroup = "";
  for(const d of DIMS){
    if(d.group !== lastGroup){ html += `<h2 style="margin-top:4px">${d.group}</h2>`; lastGroup=d.group; }
    const cur = r[d.id];
    html += `<div class="dim"><div class="lab"><span>${d.label} <span class="req">*</span></span>`+
      `<span class="hidesc">${cur===undefined?"":(d.kind==="leak"?["none","partial","full"][cur]:(cur===-1?"N/A":cur+" — "+(d.anchors[cur]||"")))}</span></div>`+
      `<div class="hint">${d.hint}</div><div class="opts ${d.kind==="leak"?"leak":""}">`;
    for(let v=0; v<=d.max; v++){
      const lbl = d.kind==="leak" ? ["none","partial","full"][v] : v;
      html += `<button data-dim="${d.id}" data-val="${v}" class="${cur===v?"on":""}">${lbl}</button>`;
    }
    if(d.na) html += `<button data-dim="${d.id}" data-val="-1" class="${cur===-1?"on":""}">N/A</button>`;
    html += `</div></div>`;
  }
  document.getElementById("rubric").innerHTML = html;
  document.querySelectorAll("#rubric .opts button").forEach(b=>{
    b.onclick = ()=>{ rec(p.pair_id)[b.dataset.dim] = parseInt(b.dataset.val,10); save(); render(); };
  });
  document.getElementById("note").value = r.note || "";
  document.getElementById("dot").className = "done-dot" + (isDone(p.pair_id)?" done":"");
}

function render(){
  const p = DATA[idx];
  const sb = document.getElementById("scopebar");
  sb.innerHTML = esc(META.scope_note) +
    ` &nbsp;·&nbsp; <a href="#" id="scopeGuide">full scoring guide →</a>`;
  sb.querySelector("#scopeGuide").onclick = e=>{ e.preventDefault(); openGuide(); };
  renderCards(p); renderRubric(p);
  const done = DATA.filter(x=>isDone(x.pair_id)).length;
  document.getElementById("prog").textContent = `${done} / ${DATA.length} done  ·  #${idx+1}`;
  document.getElementById("bar").style.width = (100*done/DATA.length)+"%";
  document.getElementById("metaline").textContent =
    `${META.n_pairs} items · ${META.blind?"task-blind":String(META.condition).toUpperCase()} · Rubric ${META.rubric}`;
}

function go(n){ idx = Math.max(0, Math.min(DATA.length-1, n)); render(); window.scrollTo(0,0); }
window.zoom = function(src){ document.getElementById("lbimg").src = src; document.getElementById("lb").style.display = "flex"; };
document.getElementById("lb").onclick = ()=> document.getElementById("lb").style.display="none";

function renderGuide(){
  let h = `<div class="scopebar" style="margin:10px 0 4px">${esc(META.scope_note)}</div>`;
  for(const d of DIMS){
    h += `<div class="gdim"><h3>${esc(d.label)}${d.na?'  (or N/A)':''}</h3>`;
    if(d.desc) h += `<div class="gdesc">${esc(d.desc)}</div>`;
    if(d.levels && d.levels.length){
      h += `<table>`;
      for(const lv of d.levels) h += `<tr><td class="lv">${esc(lv.v)}</td><td>${esc(lv.t)}</td></tr>`;
      h += `</table>`;
    }
    h += `</div>`;
  }
  if(META.grade_note && META.grade_note.length){
    h += `<div class="gdim"><h3>Backend grade (computed automatically)</h3>`+
         `<div class="gdesc">Derived from your B1–B3 scores — you don't set it.</div><table>`;
    for(const g of META.grade_note){
      const parts = g.split(" — ");
      h += `<tr><td class="lv">${esc(parts[0])}</td><td>${esc(parts[1]||"")}</td></tr>`;
    }
    h += `</table></div>`;
  }
  document.getElementById("guideBody").innerHTML = h;
}
function openGuide(){ document.getElementById("guideOv").style.display="flex"; }
function closeGuide(){ document.getElementById("guideOv").style.display="none"; }
document.getElementById("guideBtn").onclick = openGuide;
document.getElementById("guideClose").onclick = closeGuide;
document.getElementById("guideOv").addEventListener("click", e=>{ if(e.target.id==="guideOv") closeGuide(); });
document.addEventListener("keydown", e=>{ if(e.key==="Escape") closeGuide(); });

document.getElementById("prev").onclick = ()=> go(idx-1);
document.getElementById("next").onclick = ()=> go(idx+1);
document.getElementById("note").addEventListener("input", e=>{ rec(DATA[idx].pair_id).note = e.target.value; save(); });
document.getElementById("who").addEventListener("change", ()=>{ load(); render(); });
document.addEventListener("keydown", e=>{
  if(e.target.tagName==="TEXTAREA"||e.target.tagName==="INPUT") return;
  if(e.key==="ArrowLeft") go(idx-1);
  if(e.key==="ArrowRight") go(idx+1);
});

function download(name, text, type){
  const b = new Blob([text], {type}); const a = document.createElement("a");
  a.href = URL.createObjectURL(b); a.download = name; a.click(); URL.revokeObjectURL(a.href);
}
function rows(){
  const dimIds = DIMS.map(d=>d.id);
  return DATA.map(p=>{
    const r = ann[p.pair_id]||{};
    const row = {
      pair_id: p.pair_id,
      annotator: document.getElementById("who").value||"anon",
      knowledge_source: p.knowledge_source,
    };
    for(const id of dimIds) row[id] = r[id];
    row.note = r.note||"";
    return row;
  });
}
document.getElementById("exportJson").onclick = ()=>
  download("retrieval_annotations.json", JSON.stringify(rows(),null,2), "application/json");
document.getElementById("exportCsv").onclick = ()=>{
  const rs = rows(); const cols = Object.keys(rs[0]);
  const q = v => '"'+String(v==null?"":v).replace(/"/g,'""')+'"';
  const csv = [cols.join(",")].concat(rs.map(r=>cols.map(c=>q(r[c])).join(","))).join("\n");
  download("retrieval_annotations.csv", csv, "text/csv");
};

load(); renderGuide(); render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
