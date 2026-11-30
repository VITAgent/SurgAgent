#!/usr/bin/env python3
"""LLM-as-judge for Rubric B (Backend Fidelity), task-blind.

Scores each retrieval (query -> item) pair on B1/B2/B3 with the SAME rubric and
the SAME blind inputs the human annotators see (query + knowledge_source + item
text + frames for case/video items; task / GT / model / reranker score hidden).
This lets you calibrate the judge against the human 50, then run the identical
judge at scale.

Reads the FULL manifest (reports/.../pairs.json) but only exposes the blind
fields to the model. Writes a CSV joinable to the human export by ``pair_id``.

Run:
    module load python                 # or any env with `openai` installed
    pip install openai                 # if needed
    export OPENAI_API_KEY=sk-...
    python3 scripts/llm_judge_backend.py --model gpt-5
    # OpenAI-compatible endpoint / Azure / proxy:
    python3 scripts/llm_judge_backend.py --model gpt-4o --base-url https://...

Judge and human CSVs both carry pair_id + b1/b2/b3 -> compute agreement /
Cohen's kappa / Spearman(grade, reranker_score) downstream.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Strict JSON schema -> the API is REQUIRED to return exactly this shape
# (keys present, types + enums enforced), so json.loads never sees drift.
RESPONSE_SCHEMA = {
    "name": "backend_fidelity",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["b1", "b2", "b3", "rationale"],
        "properties": {
            "b1": {"type": "integer", "enum": [0, 1, 2]},
            "b2": {"type": "string", "enum": ["0", "1", "NA"]},
            "b3": {"type": "integer", "enum": [0, 1, 2]},
            "rationale": {"type": "string"},
        },
    },
}

SYSTEM_PROMPT = """\
You are an expert judge for a surgical-knowledge RETRIEVAL system. You assess \
whether a retrieved knowledge ITEM is faithful to a search QUERY.

This is TASK-BLIND: you are given ONLY the query, the knowledge source, and the \
retrieved item (text, plus image frames when the item is a video/case clip). You \
do NOT know the downstream benchmark task or the correct answer. Judge the item \
against the QUERY ALONE. When frames are attached, treat them as part of the item.

Score exactly three dimensions:

B1 - Topical match: Is the item about the entity / concept / procedure the query \
asks about?
  2 = directly on-topic; 1 = partially (shares the entity or procedure but a \
different aspect); 0 = off-topic.

B2 - Constraint compliance: If the query specifies a procedure, anatomical \
target, phase, or temporal context, does the item respect it?
  1 = respected; 0 = violated; "NA" = the query specifies no such constraint.

B3 - Information-need coverage: Does the item contain the information the query \
requests?
  2 = contains a direct answer to the query; 1 = partially covers it; 0 = does \
not cover it.

Output STRICT JSON only, no prose around it:
{"b1": 0|1|2, "b2": 0|1|"NA", "b3": 0|1|2, "rationale": "<=2 sentences"}"""


# ---- task-blind provenance strip (mirror the annotation page) --------------

def _strip_task_provenance(prov: str, label: str) -> str:
    # case (CASE) provenance names "(dataset, task)" -> drop it.
    if (label or "").upper() == "CASE":
        return re.sub(r"\s*\([^)]*\)", "", prov or "", count=1).strip()
    return prov or ""


def _strip_breadcrumb(text: str) -> str:
    # leading "case_record > autolaparo" etc. names the dataset -> drop it,
    # matching the annotation page's project_for_html so judge == human view.
    return re.sub(
        r"^(case_record|tutorial_video|textbook|guideline)\s*>\s*\S+\s*", "",
        text or "")


def backend_grade(b1, b2, b3) -> str:
    """Deterministic G0-G3 from B1/B2/B3 (b2 may be 'NA')."""
    b2_violated = (b2 == 0)
    if b1 == 0:
        return "G0"
    if b2_violated or b3 == 0:
        return "G1"
    if b3 == 1:
        return "G2"
    if b3 == 2:
        return "G3"
    return "G1"


def _data_uri(path: str) -> str | None:
    try:
        with open(path, "rb") as fh:
            b = fh.read()
        return "data:image/jpeg;base64," + base64.b64encode(b).decode()
    except OSError:
        return None


def build_messages(pair: dict, img_root: str) -> list:
    prov = _strip_task_provenance(pair.get("ev_provenance", ""),
                                  pair.get("ev_label", ""))
    label = pair.get("ev_label", "") or "ITEM"
    text = (
        f"Query: {pair.get('query', '')}\n"
        f"Knowledge source: {pair.get('knowledge_source') or pair.get('source_type', '')}\n\n"
        f"Retrieved item ({label}): {prov}\n\n"
        f"{_strip_breadcrumb(pair.get('ev_content', ''))}"
    )
    content = [{"type": "text", "text": text}]
    for rel in pair.get("retrieved_images", []) or []:
        uri = _data_uri(os.path.join(img_root, rel))
        if uri:
            content.append({"type": "image_url", "image_url": {"url": uri}})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def parse_scores(txt: str) -> dict:
    """Parse + VALIDATE. Raises ValueError on any drift so it's recorded, never
    silently mis-scored."""
    m = re.search(r"\{.*\}", txt, re.S)
    obj = json.loads(m.group(0) if m else txt)
    b1, b3 = int(obj["b1"]), int(obj["b3"])
    rb2 = obj["b2"]
    if isinstance(rb2, str) and rb2.strip().upper() in ("NA", "N/A"):
        b2 = "NA"
    else:
        b2 = int(rb2)
    if b1 not in (0, 1, 2) or b3 not in (0, 1, 2) or b2 not in (0, 1, "NA"):
        raise ValueError(f"out-of-range scores: b1={b1} b2={b2} b3={b3}")
    return {"b1": b1, "b2": b2, "b3": b3,
            "rationale": str(obj.get("rationale", ""))}


def _usage_dict(usage) -> dict:
    """Flatten an API usage object/dict. Reasoning tokens are billed as output
    but never appear in the response text, so they are the only way to know what
    a reasoning-model run actually cost."""
    if usage is None:
        return {}
    get = (usage.get if isinstance(usage, dict)
           else lambda k, d=None: getattr(usage, k, d))
    out = {"prompt_tokens": get("prompt_tokens"),
           "completion_tokens": get("completion_tokens")}
    for src, key, dest in (("completion_tokens_details", "reasoning_tokens",
                            "reasoning_tokens"),
                           ("prompt_tokens_details", "cached_tokens",
                            "cached_tokens")):
        det = get(src)
        if det is not None:
            out[dest] = (det.get(key) if isinstance(det, dict)
                         else getattr(det, key, None))
    return {k: v for k, v in out.items() if v is not None}


def _create(client, model, messages, structured):
    """One API call. structured=True uses strict json_schema; else json_object."""
    rf = ({"type": "json_schema", "json_schema": RESPONSE_SCHEMA} if structured
          else {"type": "json_object"})
    resp = client.chat.completions.create(
        model=model, messages=messages, response_format=rf)
    return resp.choices[0].message.content, _usage_dict(
        getattr(resp, "usage", None))


def judge_one(client, model: str, pair: dict, img_root: str,
              max_retries: int = 4) -> dict:
    messages = build_messages(pair, img_root)
    structured = True
    last = None
    for attempt in range(max_retries):
        try:
            raw, usage = _create(client, model, messages, structured)
            s = parse_scores(raw)
            s["grade"] = backend_grade(s["b1"], s["b2"], s["b3"])
            s["pair_id"] = pair["pair_id"]
            s["raw"] = raw
            s["usage"] = usage
            return s
        except Exception as exc:  # noqa: BLE001
            last = exc
            msg = str(exc).lower()
            # If the endpoint/model rejects strict json_schema, drop to
            # json_object for the remaining attempts.
            if structured and ("json_schema" in msg or "response_format" in msg
                               or "structured" in msg):
                structured = False
                continue
            time.sleep(1.5 * (attempt + 1))  # backoff on transient/parse errors
    raise RuntimeError(f"failed after {max_retries} attempts: {last}")


def _err_record(pid, msg):
    return {"pair_id": pid, "b1": "", "b2": "", "b3": "", "grade": "",
            "rationale": "", "raw": "", "error": msg}


def _download_text(client, file_id):
    if not file_id:
        return ""
    try:
        return client.files.content(file_id).text
    except Exception:  # noqa: BLE001
        try:
            return client.files.content(file_id).read().decode()
        except Exception:  # noqa: BLE001
            return ""


def build_batch_requests(model, to_run, img_root, req_path) -> dict:
    """Write the Batch API request JSONL. Returns custom_id -> pair_id.

    Split out from ``run_batch`` so ``--dry-run`` can produce (and check) the
    exact file that would be uploaded without touching the API.
    """
    cmap = {}
    with open(req_path, "w") as fh:
        for i, p in enumerate(to_run):
            cid = f"req_{i}"  # custom_id must be ^[a-zA-Z0-9_-]+ and <=64 chars
            cmap[cid] = p["pair_id"]
            body = {
                "model": model,
                "messages": build_messages(p, img_root),
                "response_format": {"type": "json_schema",
                                    "json_schema": RESPONSE_SCHEMA},
            }
            fh.write(json.dumps({
                "custom_id": cid, "method": "POST",
                "url": "/v1/chat/completions", "body": body}) + "\n")
    return cmap


def dry_run_batch(model, to_run, img_root, out) -> None:
    """Build the batch payload offline and report what would be sent."""
    base = out[:-4] if out.endswith(".csv") else out
    req_path = base + "_batch_requests.jsonl"
    cmap = build_batch_requests(model, to_run, img_root, req_path)
    size = os.path.getsize(req_path)
    n_img = sum(
        1 for p in to_run for c in build_messages(p, img_root)[1]["content"]
        if c.get("type") == "image_url")
    biggest = max(
        (len(line) for line in open(req_path)), default=0)
    print(f"\nDRY RUN — nothing sent. Wrote {req_path}")
    print(f"  requests:        {len(cmap)}")
    print(f"  images attached: {n_img}")
    print(f"  file size:       {size / 1e6:.1f} MB "
          f"(Batch API input limit is 200 MB)")
    print(f"  largest request: {biggest / 1e6:.2f} MB")
    print("  Inspect one with: "
          f"head -1 {req_path} | python3 -m json.tool | head -40")


def run_batch(client, model, to_run, img_root, out, poll_interval,
              completion_window):
    """Judge `to_run` via the OpenAI Batch API (flat 50%% off, async).

    Persists the batch id to ``<out>.batch.json`` BEFORE polling, so a killed
    job that is re-run resumes polling the SAME batch instead of resubmitting
    (no double charge). State is cleared once a terminal batch is downloaded, so
    the next run resubmits only still-failing/absent pairs.
    """
    base = out[:-4] if out.endswith(".csv") else out
    state_path = base + ".batch.json"
    req_path = base + "_batch_requests.jsonl"
    raw_batch = base + "_batch_output.jsonl"

    # custom_id must be ^[a-zA-Z0-9_-]+ and <=64 chars -> index ids, not pair_id.
    cmap = {f"req_{i}": p["pair_id"] for i, p in enumerate(to_run)}

    batch_id = None
    if os.path.exists(state_path):
        try:
            st = json.load(open(state_path))
            batch_id = st.get("batch_id")
            cmap = st.get("custom_map", cmap)
        except (OSError, json.JSONDecodeError):
            batch_id = None

    if not batch_id:
        cmap = build_batch_requests(model, to_run, img_root, req_path)
        with open(req_path, "rb") as fh:
            up = client.files.create(file=fh, purpose="batch")
        batch = client.batches.create(
            input_file_id=up.id, endpoint="/v1/chat/completions",
            completion_window=completion_window,
            metadata={"purpose": "backend_fidelity_judge", "model": model})
        batch_id = batch.id
        json.dump({"batch_id": batch_id, "custom_map": cmap},
                  open(state_path, "w"))
        print(f"  submitted batch {batch_id}: {len(to_run)} requests, "
              f"window={completion_window}; polling every {poll_interval}s")
    else:
        print(f"  resuming batch {batch_id} (from {state_path})")

    terminal = {"completed", "failed", "expired", "cancelled"}
    while True:
        batch = client.batches.retrieve(batch_id)
        status = getattr(batch, "status", "unknown")
        rc = getattr(batch, "request_counts", None)
        extra = f" ({rc.completed}/{rc.total}, {rc.failed} failed)" if rc else ""
        print(f"  batch {batch_id}: {status}{extra}")
        if status in terminal:
            break
        time.sleep(max(poll_interval, 5))

    out_text = _download_text(client, getattr(batch, "output_file_id", None))
    err_text = _download_text(client, getattr(batch, "error_file_id", None))
    if out_text:
        with open(raw_batch, "w") as fh:
            fh.write(out_text)

    results: dict[str, dict] = {}
    for line in out_text.splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        pid = cmap.get(str(payload.get("custom_id")))
        if not pid:
            continue
        try:
            resp = payload.get("response") or {}
            if resp.get("status_code") not in (200, None):
                raise ValueError(f"HTTP {resp.get('status_code')}")
            content = resp["body"]["choices"][0]["message"]["content"]
            s = parse_scores(content)
            s["grade"] = backend_grade(s["b1"], s["b2"], s["b3"])
            s["pair_id"] = pid
            s["raw"] = content
            s["usage"] = _usage_dict(resp["body"].get("usage"))
            results[pid] = s
        except Exception as exc:  # noqa: BLE001
            results[pid] = _err_record(pid, str(exc))
    for line in err_text.splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        pid = cmap.get(str(payload.get("custom_id")))
        if pid and pid not in results:
            results[pid] = _err_record(
                pid, json.dumps(payload.get("error") or payload)[:300])
    for p in to_run:
        results.setdefault(p["pair_id"],
                           _err_record(p["pair_id"], "no batch result"))

    # terminal batch consumed -> clear state so a re-run resubmits only failures
    try:
        os.remove(state_path)
    except OSError:
        pass
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", default="data/retrieval_eval_50/pairs.json")
    ap.add_argument("--model", default="gpt-5",
                    help="judge model id (e.g. gpt-5, gpt-4o). Use the SAME "
                         "model for the calibration 50 and the scaled run.")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible endpoint (Azure / proxy / vLLM).")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--out-dir", default="results/v0/retrieval_eval",
                    help="directory for judge outputs (csv + jsonl audit trail).")
    ap.add_argument("--out", default=None,
                    help="explicit CSV path (overrides --out-dir).")
    ap.add_argument("--models", default=None,
                    help="comma-separated AGENT model keys to judge (e.g. "
                         "qwen3_vl_32b_instruct). Default: every model in the "
                         "manifest. Filtering also tags the default output "
                         "filename, so per-model runs never collide.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true",
                    help="re-run ALL pairs, ignoring prior results (default: "
                         "resume — skip pairs already judged OK, retry failures).")
    ap.add_argument("--batch", action="store_true",
                    help="use the OpenAI Batch API (flat 50%% off, async <=24h) "
                         "instead of online calls.")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --batch: build the request file offline and "
                         "report size/count, then exit. No API key needed, "
                         "nothing sent, no cost.")
    ap.add_argument("--completion-window", default="24h",
                    help="batch completion window (default 24h).")
    ap.add_argument("--poll-interval", type=int, default=30,
                    help="seconds between batch status polls.")
    # gpt-5 list rates, USD per 1M tokens (checked 2026-07-28). Only used for
    # the printed cost line; --batch halves it.
    ap.add_argument("--price-in", type=float, default=1.25)
    ap.add_argument("--price-cached-in", type=float, default=0.125)
    ap.add_argument("--price-out", type=float, default=10.0)
    args = ap.parse_args()

    manifest = json.load(open(args.pairs))
    pairs = manifest["pairs"]
    slug = ""
    if args.models:
        want = {m.strip() for m in args.models.split(",") if m.strip()}
        missing = want - {p.get("model") for p in pairs}
        if missing:
            sys.exit(f"--models: not in {args.pairs}: {sorted(missing)}")
        pairs = [p for p in pairs if p.get("model") in want]
        slug = "_" + "+".join(sorted(want))
    if args.limit:
        pairs = pairs[:args.limit]
    img_root = os.path.dirname(os.path.abspath(args.pairs))  # for image paths
    os.makedirs(args.out_dir, exist_ok=True)
    out = args.out or os.path.join(
        args.out_dir, f"llm_judge_{args.model.replace('/', '_')}{slug}.csv")
    raw_out = out[:-4] + ".jsonl" if out.endswith(".csv") else out + ".jsonl"

    # Resume: carry over pairs already judged OK (valid grade, no error) from a
    # prior run's JSONL; only run the rest. Failed/absent pairs are re-run.
    # --overwrite ignores the prior file entirely.
    done: dict[str, dict] = {}
    if not args.overwrite and os.path.exists(raw_out):
        for line in open(raw_out):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("pair_id") and r.get("grade") and not r.get("error"):
                done[r["pair_id"]] = r
    to_run = [p for p in pairs if p["pair_id"] not in done]

    print(f"Judging with {args.model} (task-blind, rubric B) -> {out}")
    if args.models:
        print(f"  agent models: {args.models}")
    print(f"  {len(pairs)} pairs | {len(done)} already done (skipped) | "
          f"{len(to_run)} to run"
          + ("  [--overwrite]" if args.overwrite else ""))

    if args.dry_run:
        if not args.batch:
            sys.exit("--dry-run is only meaningful with --batch.")
        if not to_run:
            sys.exit("Nothing to run (all pairs already judged).")
        dry_run_batch(args.model, to_run, img_root, out)
        return

    results: dict[str, dict] = dict(done)
    if to_run:
        if not args.api_key and not args.base_url:
            sys.exit("No API key. Set OPENAI_API_KEY or pass --api-key / "
                     "--base-url.")
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit("`openai` not installed. Run: pip install openai")
        client = OpenAI(api_key=args.api_key, base_url=args.base_url)
        if args.batch:
            results.update(run_batch(client, args.model, to_run, img_root, out,
                                     args.poll_interval, args.completion_window))
        else:
            n_err = 0
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = {ex.submit(judge_one, client, args.model, p, img_root,
                                  args.max_retries): p for p in to_run}
                for i, fut in enumerate(as_completed(futs), 1):
                    p = futs[fut]
                    try:
                        r = fut.result()
                        results[r["pair_id"]] = r
                    except Exception as exc:  # noqa: BLE001 - record & continue
                        n_err += 1
                        results[p["pair_id"]] = _err_record(p["pair_id"], str(exc))
                    if i % 10 == 0 or i == len(to_run):
                        print(f"  {i}/{len(to_run)} run ({n_err} errors)")

    errors = sum(1 for r in results.values() if r.get("error"))
    ordered = [results[p["pair_id"]] for p in pairs if p["pair_id"] in results]
    # 1) parsed scores -> CSV (for analysis / joins by pair_id)
    cols = ["pair_id", "judge_model", "b1", "b2", "b3", "grade", "rationale"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in ordered:
            w.writerow({**{c: r.get(c, "") for c in cols},
                        "judge_model": args.model})
    # 2) full audit trail (raw model JSON + parsed + any error) -> JSONL sidecar
    with open(raw_out, "w") as fh:
        for r in ordered:
            fh.write(json.dumps({**r, "judge_model": args.model}) + "\n")

    graded = [r for r in ordered if r.get("grade")]
    dist = {g: sum(1 for r in graded if r["grade"] == g)
            for g in ("G0", "G1", "G2", "G3")}
    p_at_1 = (sum(1 for r in graded if r["grade"] in ("G2", "G3"))
              / len(graded)) if graded else 0.0
    print(f"\nWrote {out}  ({len(graded)} graded, {errors} errors)")
    print(f"  raw audit trail -> {raw_out}")
    print(f"  grade dist: {dist}")
    print(f"  Backend Precision@1 (share G>=2): {p_at_1:.2f}")

    # What the run actually cost. Reasoning tokens are billed as output but are
    # invisible in the response text, so this is the only honest accounting.
    tk = {}
    for r in ordered:
        for k, v in (r.get("usage") or {}).items():
            tk[k] = tk.get(k, 0) + (v or 0)
    if tk:
        pin, pout = tk.get("prompt_tokens", 0), tk.get("completion_tokens", 0)
        cached, reas = tk.get("cached_tokens", 0), tk.get("reasoning_tokens", 0)
        cost = (pin - cached) / 1e6 * args.price_in \
            + cached / 1e6 * args.price_cached_in + pout / 1e6 * args.price_out
        if args.batch:
            cost /= 2
        print(f"  tokens: input {pin:,} (cached {cached:,}) | "
              f"output {pout:,} (reasoning {reas:,})")
        print(f"  cost at ${args.price_in}/${args.price_out} per 1M"
              + (" with batch -50%" if args.batch else "")
              + f": ${cost:.2f}   ({len(ordered)} requests, "
              f"${cost / max(1, len(ordered)) * 1000:.2f}/1k)")
        print("    ^ list rates default to gpt-5; override with --price-in / "
              "--price-out if they change.")
    if errors:
        print(f"  ⚠ {errors} item(s) errored — see the 'error' field in the "
              f".jsonl; re-run to retry just those (results overwrite).")


if __name__ == "__main__":
    main()
