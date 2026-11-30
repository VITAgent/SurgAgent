#!/usr/bin/env python3
"""Analyze Backend-Fidelity annotations: human vs LLM-judge, and IAA.

Consumes the CSVs exported by the annotation page (humans) and by
``llm_judge_backend.py`` (judge), joins them to the eval set for the reranker
score, and reports:

  * coverage per rater
  * human <-> judge agreement per dimension (exact % + Cohen's kappa;
    linear-weighted for the ordinal B1/B3/grade, unweighted for B2)
  * Backend Precision@1 (share grade >= G2), overall, by source family, by
    retrieval modality (text / image / video), and by agent model
  * agent model x modality cross-tabs (Precision@1 and mean grade gain), so a
    "images beat text" claim can be checked *within* each agent's own queries
    instead of only in the pooled set
  * Spearman(backend grade, Jina reranker score) per rater
  * pairwise agreement (exact % + weighted kappa) for every human-human and
    human-judge pair, each also split by source family, plus a summary of
    whether the judge lands inside the human-human band

Backend grade is recomputed from B1/B2/B3 for every rater (humans only score the
three dimensions; the grade is derived), so it is always consistent.

Pure stdlib — no numpy/scipy needed (this node has neither by default).

    python3 scripts/analyze_backend_annotations.py \
        --human alice.csv bob.csv \
        --judge data/retrieval_eval_50/llm_judge_gpt-5.csv

Notes
-----
* B2 "N/A" is written as -1 by the page and as "NA" by the judge; both normalize
  to NA here.
* nDCG@5 is intentionally NOT reported: retrieve returns one item per call
  (top-1), so this set has no 5-item ranked lists. Mean grade-gain (0..3) and
  Precision@1 are the meaningful aggregates; nDCG@5 needs a multi-result run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict


# ---------------------------------------------------------------------------
# normalization + grade
# ---------------------------------------------------------------------------

def _norm_ord(v):
    """B1/B3: int 0/1/2 or None."""
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "nan"):
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _norm_b2(v):
    """B2: 0, 1, or 'NA' (from -1 or 'NA'); None if missing."""
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "nan"):
        return None
    if s.lower() in ("na", "-1"):
        return "NA"
    try:
        return int(float(s))
    except ValueError:
        return None


def backend_grade(b1, b2, b3):
    """G0..G3 from B1/B2/B3, or None if any dimension is missing."""
    if b1 is None or b2 is None or b3 is None:
        return None
    if b1 == 0:
        return "G0"
    if b2 == 0 or b3 == 0:      # B2 violated (NA/1 are not 0), or no coverage
        return "G1"
    if b3 == 1:
        return "G2"
    if b3 == 2:
        return "G3"
    return "G1"


GRADE_NUM = {"G0": 0, "G1": 1, "G2": 2, "G3": 3}

# Retrieval MODALITY of a returned item. Every item carries text; the axis is
# what *else* rides along: nothing / one still / a sampled clip.
#   text  -- textbook, guideline   : prose only
#   image -- case_record           : prose + 1 representative frame
#   video -- tutorial_video        : prose + <=4 frames sampled from the clip
# NOTE: modality is confounded with corpus here (image == same-dataset surgical
# footage, text == general literature), so a modality gap is not a clean
# modality effect -- read it next to the by-source table.
MODALITY = {
    "textbook": "text", "guideline": "text",
    "case_record": "image", "tutorial_video": "video",
}
MODALITY_ORDER = ["text", "image", "video"]


# ---------------------------------------------------------------------------
# stats (pure python)
# ---------------------------------------------------------------------------

def cohen_kappa(a, b, categories, weights="linear"):
    """Weighted Cohen's kappa over paired label lists a, b.

    weights: 'linear' (ordinal) or 'nominal' (unweighted).
    Returns None if undefined (e.g. <2 usable pairs or a rater is constant with
    perfect agreement handled as 1.0).
    """
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return None, 0
    cats = list(categories)
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)

    def dist(i, j):
        if weights == "nominal" or k <= 1:
            return 0.0 if i == j else 1.0
        return abs(i - j) / (k - 1)

    o = defaultdict(int)
    ra = defaultdict(int)
    rb = defaultdict(int)
    for x, y in pairs:
        o[(idx[x], idx[y])] += 1
        ra[idx[x]] += 1
        rb[idx[y]] += 1
    num = sum(dist(i, j) * o.get((i, j), 0) for i in range(k) for j in range(k))
    den = sum(dist(i, j) * ra[i] * rb[j] / n
              for i in range(k) for j in range(k))
    if den == 0:
        # no expected disagreement -> perfect if observed disagreement is 0
        return (1.0 if num == 0 else 0.0), n
    return 1.0 - num / den, n


def exact_agreement(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None, 0
    return sum(1 for x, y in pairs if x == y) / len(pairs), len(pairs)


def _rankdata(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # average rank (1-based)
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


def spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None, len(pairs)
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    rx, ry = _rankdata(xs), _rankdata(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if vx == 0 or vy == 0:
        return None, n
    return cov / (vx * vy), n


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def load_pairs(path):
    """pair_id -> {source_type, ev_score, dataset, task, model}."""
    out = {}
    if path.endswith(".jsonl"):
        rows = (json.loads(l) for l in open(path) if l.strip())
    else:
        rows = json.load(open(path)).get("pairs", [])
    for p in rows:
        out[p["pair_id"]] = {
            "source_type": p.get("source_type"),
            "modality": MODALITY.get(p.get("source_type")),
            "n_frames": len(p.get("retrieved_images") or []),
            "ev_score": p.get("ev_score"),
            "dataset": p.get("dataset"),
            "task": p.get("task"),
            "model": p.get("model"),
        }
    return out


_XL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_xlsx(path):
    """First sheet of an .xlsx -> list of dicts keyed by the header row.

    Experts return the annotation page's export as a spreadsheet; parsing it
    directly avoids a manual CSV conversion step per annotator. Pure stdlib
    (this node has no openpyxl/pandas).
    """
    import xml.etree.ElementTree as ET
    import zipfile

    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_XL + "si"):
                shared.append("".join(t.text or "" for t in si.iter(_XL + "t")))
        sheet = sorted(n for n in z.namelist()
                       if n.startswith("xl/worksheets/") and n.endswith(".xml"))[0]
        grid = []
        for row in ET.fromstring(z.read(sheet)).iter(_XL + "row"):
            cur = {}
            for c in row.iter(_XL + "c"):
                col = "".join(ch for ch in c.get("r", "") if ch.isalpha())
                v = c.find(_XL + "v")
                if v is None:
                    inline = c.find(_XL + "is")
                    val = ("".join(t.text or "" for t in inline.iter(_XL + "t"))
                           if inline is not None else "")
                elif c.get("t") == "s":
                    val = shared[int(v.text)]
                else:
                    val = v.text or ""
                cur[col] = val
            grid.append(cur)
    if not grid:
        return []
    header = grid[0]
    return [{header[col]: r.get(col, "") for col in header if col in header}
            for r in grid[1:]]


def load_ratings(path):
    """(rater_name, {pair_id: {b1,b2,b3,grade}}). Accepts .csv or .xlsx."""
    if path.endswith(".xlsx"):
        rows = read_xlsx(path)
    else:
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
    if not rows:
        return os.path.basename(path), {}
    cols = rows[0].keys()
    if "annotator" in cols:
        names = {r.get("annotator", "").strip() for r in rows if r.get("annotator")}
        rater = names.pop() if len(names) == 1 else os.path.basename(path)
    elif "judge_model" in cols:
        names = {r.get("judge_model", "").strip() for r in rows if r.get("judge_model")}
        rater = ("judge:" + names.pop()) if len(names) == 1 else "judge:" + os.path.basename(path)
    else:
        rater = os.path.basename(path)
    data = {}
    for r in rows:
        b1, b2, b3 = _norm_ord(r.get("b1")), _norm_b2(r.get("b2")), _norm_ord(r.get("b3"))
        data[r["pair_id"]] = {"b1": b1, "b2": b2, "b3": b3,
                              "grade": backend_grade(b1, b2, b3)}
    return rater, data


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _col(ratings, pair_ids, dim):
    return [ratings.get(pid, {}).get(dim) for pid in pair_ids]


def precision_at_1(ratings, pair_ids):
    g = [ratings.get(pid, {}).get("grade") for pid in pair_ids]
    g = [x for x in g if x is not None]
    if not g:
        return None, 0
    return sum(1 for x in g if x in ("G2", "G3")) / len(g), len(g)


def mean_gain(ratings, pair_ids):
    g = [GRADE_NUM.get(ratings.get(pid, {}).get("grade")) for pid in pair_ids]
    g = [x for x in g if x is not None]
    return (sum(g) / len(g), len(g)) if g else (None, 0)


def fmt(x):
    return "  n/a" if x is None else f"{x:+.3f}" if x < 0 else f"{x:.3f}"


def auroc(scores, labels):
    """P(score of a good item > score of a bad one). Rank-sum, pure stdlib."""
    pr = [(s, l) for s, l in zip(scores, labels)
          if s is not None and l is not None]
    pos = sum(1 for _, l in pr if l)
    neg = len(pr) - pos
    if not pos or not neg:
        return None, len(pr)
    r = _rankdata([s for s, _ in pr])
    rs = sum(rk for rk, (_, l) in zip(r, pr) if l)
    return (rs - pos * (pos + 1) / 2) / (pos * neg), len(pr)


def retriever_calibration(raters, pairs, all_ids):
    """Is the reranker score the tool already returns actually informative?

    This separates two very different failure modes: a miscalibrated RETRIEVER
    (its own confidence means nothing) vs an AGENT that issues out-of-coverage
    queries and then ignores the low score it is handed. The score is part of
    the observation, so a high AUROC here says the backend did its job and the
    remaining error is attributable to query behaviour.
    """
    ev = {pid: pairs[pid].get("ev_score") for pid in all_ids}
    if not any(v is not None for v in ev.values()):
        return {}
    out = {}
    print("\n=== retriever calibration: reranker score vs judged relevance ===")
    print("  " + "rater".ljust(28) + f"{'n':>5s}{'rho(grade)':>12s}"
          f"{'AUROC(G>=2)':>13s}")
    for name, r in raters:
        ids = [pid for pid in all_ids if r.get(pid, {}).get("grade")]
        g = [GRADE_NUM[r[pid]["grade"]] for pid in ids]
        rho, _ = spearman(g, [ev[pid] for pid in ids])
        au, n = auroc([ev[pid] for pid in ids], [x >= 2 for x in g])
        out[name] = {"spearman": rho, "auroc": au, "n": n}
        print("  " + name.ljust(28) + f"{n:5d}{fmt(rho):>12s}{fmt(au):>13s}")

    # Same, inside each source: rules out "the score merely encodes which
    # corpus was queried".
    name, r = raters[-1]
    fams = sorted({pairs[pid].get("source_type") for pid in all_ids} - {None})
    if len(fams) > 1:
        print(f"  within source ({name}):", end="")
        for f in fams:
            ids = [pid for pid in all_ids
                   if pairs[pid].get("source_type") == f and r.get(pid, {}).get("grade")]
            g = [GRADE_NUM[r[pid]["grade"]] for pid in ids]
            au, n = auroc([ev[pid] for pid in ids], [x >= 2 for x in g])
            if au is not None:
                print(f"  {f} {au:.2f}(n={n})", end="")
        print()

    # What a threshold on the already-returned score would buy. The tool has no
    # threshold by design (rank-1 always returns its best match plus the score);
    # acting on it is the agent's job.
    base, _ = precision_at_1(r, [pid for pid in all_ids if r.get(pid, {}).get("grade")])
    if base is not None:
        print(f"  threshold policy on the score the agent already sees "
              f"({name}):")
        print(f"    accept all (current)      precision {base:6.1%}   keeps 100%")
        out["threshold"] = {}
        for t in (0.35, 0.45, 0.55, 0.65):
            keep = [pid for pid in all_ids
                    if (ev[pid] or 0) >= t and r.get(pid, {}).get("grade")]
            p1, n = precision_at_1(r, keep)
            if p1 is None:
                continue
            tot = sum(1 for pid in all_ids if r.get(pid, {}).get("grade"))
            out["threshold"][str(t)] = {"precision": p1, "kept": n / tot}
            print(f"    accept score >= {t:.2f}      precision {p1:6.1%} "
                  f"(+{100 * (p1 - base):4.1f} pp)   keeps {n / tot:4.0%} (n={n})")
    return out


def merge_same_name(rated):
    """Combine rater files that share a name.

    Judging per agent model writes one CSV per model, all tagged
    ``judge_model=gpt-5`` and covering disjoint pair sets — they are one rater
    split across files, so merge them instead of reporting three near-empty
    columns. Overlapping pair_ids are flagged (later file wins).
    """
    merged, order = {}, []
    for name, data in rated:
        if name not in merged:
            merged[name], _ = {}, order.append(name)
        dup = set(merged[name]) & set(data)
        if dup:
            print(f"  ! {name}: {len(dup)} pair_id(s) in >1 file — later wins")
        merged[name].update(data)
    if len(merged) < len(rated):
        for n in order:
            print(f"  merged -> {n}  ({len(merged[n])} pairs)")
    return [(n, merged[n]) for n in order]


def crosstab(title, raters, pairs, all_ids, row_key, col_key, metric="p1",
             col_order=None):
    """Per-rater table of Backend Precision@1 (or mean grade gain) with margins.

    ``metric='p1'`` -> share of grade >= G2; ``'gain'`` -> mean grade 0..3.
    """
    rows = sorted({pairs[pid].get(row_key) for pid in all_ids} - {None})
    cols = sorted({pairs[pid].get(col_key) for pid in all_ids} - {None},
                  key=lambda c: (col_order.index(c) if col_order and c in
                                 col_order else 99, str(c)))
    if not rows or not cols:
        return {}
    fn = precision_at_1 if metric == "p1" else mean_gain
    rlab = max(24, max(len(str(r)) for r in rows) + 2)
    w = 15
    out = {}
    for name, r in raters:
        unit = "Backend Precision@1" if metric == "p1" else "mean grade gain (0-3)"
        print(f"\n--- {name} — {unit}: {title} ---")
        print("  " + "".ljust(rlab)
              + "".join(f"{str(c):>{w}s}" for c in cols) + f"{'all':>{w}s}")
        out[name] = {}
        for rv in list(rows) + [None]:  # None = the column-margin row ("all")
            ids_row = [pid for pid in all_ids
                       if rv is None or pairs[pid].get(row_key) == rv]
            cells = []
            for cv in list(cols) + [None]:
                ids = [pid for pid in ids_row
                       if cv is None or pairs[pid].get(col_key) == cv]
                val, n = fn(r, ids)
                if val is None:
                    cells.append("     —")
                elif metric == "p1":
                    cells.append(f"{val:5.0%}({n})")
                else:
                    cells.append(f"{val:5.2f}({n})")
                if rv is not None:
                    out[name].setdefault(str(rv), {})[str(cv or "all")] = val
            print("  " + str(rv if rv is not None else "all").ljust(rlab)
                  + "".join(f"{c:>{w}s}" for c in cells))
    return out


SPECS = [("b1", [0, 1, 2], "linear"), ("b2", [0, 1, "NA"], "nominal"),
         ("b3", [0, 1, 2], "linear"),
         ("grade", ["G0", "G1", "G2", "G3"], "linear")]


def compare(name_a, ra, name_b, rb, pair_ids, pairs=None, key="source_type"):
    """Pairwise agreement: overall per dimension, then kappa split by ``key``.

    The per-source split is what localizes a disagreement — two raters can look
    mediocre overall while agreeing perfectly on three of four corpora.
    """
    print(f"\n=== {name_a}  vs  {name_b} ===")
    print(f"  {'dim':6s} {'exact':>7s} {'kappa':>8s}   n")
    out = {}
    for dim, cats, w in SPECS:
        ca, cb = _col(ra, pair_ids, dim), _col(rb, pair_ids, dim)
        ex, _ = exact_agreement(ca, cb)
        kp, nk = cohen_kappa(ca, cb, cats, w)
        out[dim] = kp
        exs = "  n/a" if ex is None else f"{ex:6.1%}"
        print(f"  {dim:6s} {exs:>7s} {fmt(kp):>8s}  {nk:3d}")
    if not pairs:
        return out
    levels = sorted({pairs[pid].get(key) for pid in pair_ids} - {None})
    if len(levels) < 2:
        return out
    lab = max(14, max(len(str(v)) for v in levels) + 2)
    print(f"\n  kappa (exact%) by {key.replace('_', ' ')}:")
    print("    " + "subset".ljust(lab) + f"{'n':>4s}"
          + "".join(f"{d:>14s}" for d, _, _ in SPECS))
    out["by_" + key] = {}
    paradox = []
    for v in levels:
        ids = [pid for pid in pair_ids if pairs[pid].get(key) == v]
        cells, n_used, row = [], 0, {}
        for dim, cats, w in SPECS:
            ca, cb = _col(ra, ids, dim), _col(rb, ids, dim)
            kp, nk = cohen_kappa(ca, cb, cats, w)
            ex, _ = exact_agreement(ca, cb)
            row[dim] = {"kappa": kp, "exact": ex}
            n_used = max(n_used, nk)
            cells.append(f"{fmt(kp)}({ex:.0%})" if ex is not None else fmt(kp))
            # Kappa collapses toward 0 when a subset has almost no marginal
            # variance (e.g. everyone scores b1=2 on same-dataset clips), even
            # at ~90% exact agreement. Flag it so it isn't read as disagreement.
            if ex is not None and ex >= 0.8 and kp is not None and kp < 0.2:
                paradox.append(f"{v}/{dim}")
        out["by_" + key][str(v)] = row
        print("    " + str(v).ljust(lab) + f"{n_used:4d}"
              + "".join(f"{c:>14s}" for c in cells))
    if paradox:
        print(f"    ! low kappa despite >=80% exact agreement at "
              f"{', '.join(paradox)} — too little score variance in that "
              f"subset for kappa to be meaningful; read the exact%.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", default="data/retrieval_eval_50/pairs.jsonl")
    ap.add_argument("--human", nargs="*", default=[])
    ap.add_argument("--judge", nargs="*", default=[])
    ap.add_argument("--out",
                    default="results/v0/retrieval_eval/analysis_summary.json",
                    help="JSON summary path (dir auto-created).")
    args = ap.parse_args()

    if not args.human and not args.judge:
        raise SystemExit("Provide at least one --human or --judge CSV.")
    pairs = load_pairs(args.pairs)
    all_ids = list(pairs)

    humans = merge_same_name([load_ratings(p) for p in args.human])
    judges = merge_same_name([load_ratings(p) for p in args.judge])
    raters = humans + judges

    print(f"Eval set: {len(all_ids)} pairs  ({args.pairs})")
    print("\n--- coverage & Backend Precision@1 (share grade >= G2) ---")
    print(f"  {'rater':28s} {'scored':>7s} {'P@1':>7s} {'meanGain':>9s} {'ρ(grade,rerank)':>16s}")
    ev = {pid: pairs[pid]["ev_score"] for pid in all_ids}
    for name, r in raters:
        scored = sum(1 for pid in all_ids if r.get(pid, {}).get("grade") is not None)
        p1, _ = precision_at_1(r, all_ids)
        mg, _ = mean_gain(r, all_ids)
        gn = [GRADE_NUM.get(r.get(pid, {}).get("grade")) for pid in all_ids]
        rho, _ = spearman(gn, [ev[pid] for pid in all_ids])
        p1s = "  n/a" if p1 is None else f"{p1:6.1%}"
        mgs = "  n/a" if mg is None else f"{mg:8.2f}"
        print(f"  {name:28s} {scored:5d}   {p1s:>7s} {mgs:>9s} {fmt(rho):>16s}")

    # Backend Precision@1 broken down by a pair attribute, per rater
    def breakdown(title, key, order=None, show=True):
        levels = sorted({pairs[pid].get(key) for pid in all_ids} - {None},
                        key=lambda v: (order.index(v) if order and v in order
                                       else 99, str(v)))
        if len(levels) < 2:
            return {}
        width = max(14, max(len(str(v)) for v in levels) + 2)
        if show:
            print(f"\n--- Backend Precision@1 by {title} ---")
            print("  " + "rater".ljust(28)
                  + "".join(f"{v:>{width}s}" for v in levels))
        cell_vals = {}
        for name, r in raters:
            cells = []
            for v in levels:
                ids = [pid for pid in all_ids if pairs[pid].get(key) == v]
                p1, n = precision_at_1(r, ids)
                cell_vals[(name, v)] = p1
                cells.append("     n/a" if p1 is None else f"{p1:6.0%}({n})")
            if show:
                print("  " + name.ljust(28)
                      + "".join(f"{c:>{width}s}" for c in cells))
        return {n: {v: cell_vals[(n, v)] for v in levels} for n, _ in raters}

    by_source = breakdown("source family", "source_type")
    by_modality = breakdown("modality (text / image / video)", "modality",
                            MODALITY_ORDER)

    # The headline table when several models are pooled: does the text/image/
    # video gap hold up *within* each agent's own queries? Its "all" column is
    # the per-model P@1, so the flat by-model table is only printed when this
    # cross-tab can't be (single-modality set).
    xt_p1 = crosstab("agent model × modality", raters, pairs, all_ids,
                     "model", "modality", "p1", MODALITY_ORDER)
    xt_gain = crosstab("agent model × modality", raters, pairs, all_ids,
                       "model", "modality", "gain", MODALITY_ORDER)
    by_model = breakdown("agent model", "model", show=not xt_p1)
    calib = retriever_calibration(raters, pairs, all_ids)
    if xt_p1:
        print("\n  NOTE: modality is confounded with corpus — 'image' is only "
              "case_record\n  (same-dataset surgical footage, the leakage-prone "
              "source) and 'text' is only\n  textbook+guideline (general "
              "literature). Read this next to the by-source table\n  before "
              "calling it a modality effect.")

    # human <-> human (IAA) — the reference band the judge has to land inside
    agree, hh_keys = {}, set()
    for i in range(len(humans)):
        for j in range(i + 1, len(humans)):
            (na, ra), (nb, rb) = humans[i], humans[j]
            k = f"{na} vs {nb}"
            hh_keys.add(k)
            agree[k] = compare(na, ra, nb, rb, all_ids, pairs)

    # human <-> judge
    for hn, hr in humans:
        for jn, jr in judges:
            agree[f"{hn} vs {jn}"] = compare(hn, hr, jn, jr, all_ids, pairs)

    # Is the judge inside the human-human band? That, not a raw kappa value, is
    # what licenses scaling the judge to the full set.
    if hh_keys and judges:
        cols = [d for d, _, _ in SPECS]
        print("\n=== agreement summary (weighted kappa) ===")
        print("  " + "pair".ljust(38) + "".join(f"{c:>8s}" for c in cols))
        for k, v in agree.items():
            tag = k + ("  (human-human)" if k in hh_keys else "")
            print("  " + tag.ljust(38)
                  + "".join(f"{fmt(v.get(c)):>8s}" for c in cols))
        print()
        for c in cols:
            band = [agree[k][c] for k in hh_keys if agree[k].get(c) is not None]
            jud = [v[c] for k, v in agree.items()
                   if k not in hh_keys and v.get(c) is not None]
            if band and jud:
                print(f"  {c:6s} human-human {min(band):.3f}"
                      + (f"-{max(band):.3f}" if len(band) > 1 else "")
                      + f" | human-judge {min(jud):.3f}-{max(jud):.3f}"
                      + ("   judge inside the human band"
                         if min(jud) >= min(band) else ""))
    elif len(humans) >= 2:
        print("\n=== inter-annotator agreement (avg pairwise) ===")
        for dim, cats, w in SPECS:
            ks = []
            for i in range(len(humans)):
                for j in range(i + 1, len(humans)):
                    kp, _ = cohen_kappa(_col(humans[i][1], all_ids, dim),
                                        _col(humans[j][1], all_ids, dim), cats, w)
                    if kp is not None:
                        ks.append(kp)
            avg = sum(ks) / len(ks) if ks else None
            print(f"  {dim:6s} mean kappa {fmt(avg)}  ({len(ks)} pairs of raters)")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        summary = {
            "n_pairs": len(all_ids),
            "raters": [n for n, _ in raters],
            "precision_at_1": {
                n: precision_at_1(r, all_ids)[0] for n, r in raters},
            "precision_at_1_by_source": by_source,
            "precision_at_1_by_modality": by_modality,
            "precision_at_1_by_model": by_model,
            "precision_at_1_model_x_modality": xt_p1,
            "mean_gain_model_x_modality": xt_gain,
            "agreement_weighted_kappa": agree,
            "retriever_calibration": calib,
            "spearman_grade_reranker": {
                n: spearman([GRADE_NUM.get(r.get(pid, {}).get("grade"))
                             for pid in all_ids],
                            [ev[pid] for pid in all_ids])[0]
                for n, r in raters},
        }
        json.dump(summary, open(args.out, "w"), indent=2)
        print(f"\nWrote summary -> {args.out}")


if __name__ == "__main__":
    main()
