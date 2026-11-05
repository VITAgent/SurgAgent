#!/usr/bin/env python3
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"

COEF_BY_DATASET_TASK: Dict[Tuple[str, str], int] = {
    ("multibypass140", "phase_recognition"): 20,
    ("cholec80", "phase_recognition"): 20,
    ("grasp", "phase_recognition"): 30,
    ("autolaparo", "phase_recognition"): 30,
    ("cataract-101", "phase_recognition"): 10,
    ("heichole", "action_recognition"): 15,
    ("cholect50", "tool_detection"): 20,
    ("cataracts", "tool_detection"): 5,
}


def _load_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _answer_key(row: Dict[str, Any]) -> str:
    answer = row.get('answer', row.get('ground_truth'))
    return json.dumps(answer, sort_keys=True, ensure_ascii=True, default=str)


def _video_key(row: Dict[str, Any]) -> str:
    md = row.get('metadata') or {}
    if not isinstance(md, dict):
        md = {}
    return str(md.get('video_id') or md.get('case_id') or md.get('clip_id') or row.get('id') or 'unknown')


def _time_key(row: Dict[str, Any]) -> Tuple[float, int]:
    md = row.get('metadata') or {}
    if not isinstance(md, dict):
        md = {}
    media = row.get('media') or []
    ts = None
    if isinstance(media, list) and media:
        first = media[0]
        if isinstance(first, dict):
            ts = first.get('timestamp_sec')
            if ts is None:
                ts = first.get('second_index')
            if ts is None:
                ts = first.get('frame_index')
    if ts is None:
        ts = md.get('timestamp_sec')
    if ts is None:
        ts = md.get('interval_start_sec')
    if ts is None:
        ts = md.get('frame_id')
    try:
        return (float(ts), 0)
    except Exception:
        return (0.0, 0)


def _evenly_spaced_positions(n_items: int, keep: int) -> List[int]:
    if keep >= n_items:
        return list(range(n_items))
    if keep <= 0:
        return []
    if keep == 1:
        return [n_items // 2]
    return sorted({round(i * (n_items - 1) / (keep - 1)) for i in range(keep)})


def _largest_remainder(total: int, weights: List[int]) -> List[int]:
    if total <= 0 or not weights:
        return [0 for _ in weights]
    weight_sum = sum(weights)
    if weight_sum <= 0:
        out = [0 for _ in weights]
        for i in range(min(total, len(out))):
            out[i] += 1
        return out
    raw = [total * w / weight_sum for w in weights]
    base = [int(x) for x in raw]
    remainder = total - sum(base)
    order = sorted(range(len(weights)), key=lambda i: (raw[i] - base[i], weights[i]), reverse=True)
    for idx in order[:remainder]:
        base[idx] += 1
    return base


def _downsample_rows(rows: List[Dict[str, Any]], coef: int) -> List[Dict[str, Any]]:
    if not rows:
        return []
    videos = {_video_key(r) for r in rows}
    classes = {_answer_key(r) for r in rows}
    target = min(len(rows), len(videos) * len(classes) * coef)

    buckets: Dict[Tuple[str, str], List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        buckets[(_video_key(row), _answer_key(row))].append((idx, row))

    bucket_items = []
    for key, items in buckets.items():
        items_sorted = sorted(items, key=lambda pair: (_time_key(pair[1]), pair[0]))
        bucket_items.append((key, items_sorted))

    mandatory = len(bucket_items)
    if mandatory >= target:
        selected_bucket_positions = _evenly_spaced_positions(len(bucket_items), target)
        kept_indices = sorted(bucket_items[pos][1][0][0] for pos in selected_bucket_positions)
        return [rows[i] for i in kept_indices]

    remaining = target - mandatory
    extras_capacity = [max(0, len(items) - 1) for _key, items in bucket_items]
    extras_alloc = [0 for _ in bucket_items]
    remaining_capacity = sum(extras_capacity)
    if remaining > 0 and remaining_capacity > 0:
        planned = _largest_remainder(min(remaining, remaining_capacity), extras_capacity)
        extras_alloc = [min(cap, want) for cap, want in zip(extras_capacity, planned)]
        leftover = min(remaining, remaining_capacity) - sum(extras_alloc)
        if leftover > 0:
            order = sorted(range(len(bucket_items)), key=lambda i: extras_capacity[i] - extras_alloc[i], reverse=True)
            for idx in order:
                if leftover <= 0:
                    break
                room = extras_capacity[idx] - extras_alloc[idx]
                if room <= 0:
                    continue
                take = min(room, leftover)
                extras_alloc[idx] += take
                leftover -= take

    kept_indices: set[int] = set()
    for bucket_idx, (_key, items) in enumerate(bucket_items):
        keep = 1 + extras_alloc[bucket_idx]
        chosen_positions = _evenly_spaced_positions(len(items), keep)
        for pos in chosen_positions:
            kept_indices.add(items[pos][0])

    return [row for idx, row in enumerate(rows) if idx in kept_indices]


def _output_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_downsample.jsonl")


def main() -> None:
    candidates = sorted(
        p for p in DATA_ROOT.glob('**/*.jsonl')
        if '_downsample' not in p.stem and not p.stem.endswith('_debug') and 'test' in p.parts
    )
    summaries: List[str] = []
    for path in candidates:
        rows = _load_rows(path)
        parts = path.relative_to(DATA_ROOT).parts
        if len(parts) < 3:
            continue
        dataset = parts[0]
        stem = path.stem
        task = stem
        coef = COEF_BY_DATASET_TASK.get((dataset, task))
        if coef is None:
            out_rows = rows
            mode = 'copy'
        else:
            out_rows = _downsample_rows(rows, coef)
            mode = f'downsample_x{coef}'
        out_path = _output_path(path)
        out_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out_rows), encoding='utf-8')
        summaries.append(f"{path.relative_to(REPO_ROOT)} -> {out_path.relative_to(REPO_ROOT)} [{mode}] {len(rows)} -> {len(out_rows)}")
    for line in summaries:
        print(line)


if __name__ == '__main__':
    main()
