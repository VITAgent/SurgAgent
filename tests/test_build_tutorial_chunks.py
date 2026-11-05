from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

import pytest

from scripts.knowledge_base import build_tutorial_chunks as mod


# ---------------------------------------------------------------------------
# parse_vtt_timestamp
# ---------------------------------------------------------------------------


def test_parse_vtt_timestamp_hh_mm_ss():
    assert mod.parse_vtt_timestamp("00:01:02.345") == pytest.approx(62.345)


def test_parse_vtt_timestamp_large():
    assert mod.parse_vtt_timestamp("01:02:03.000") == pytest.approx(3723.0)


def test_parse_vtt_timestamp_mm_ss():
    assert mod.parse_vtt_timestamp("02:34.500") == pytest.approx(154.5)


# ---------------------------------------------------------------------------
# parse_manual_vtt — transition cue filtering
# ---------------------------------------------------------------------------

_ROLLING_VTT = textwrap.dedent("""\
    WEBVTT
    Kind: captions

    00:00:00.000 --> 00:00:05.000
    hello I'm sharing a case of hernia repair

    00:00:05.000 --> 00:00:05.010
    hello I'm sharing a case of hernia repair

    00:00:05.010 --> 00:00:10.000
    hello I'm sharing a case of hernia repair
    we start by identifying the defect

    00:00:10.000 --> 00:00:10.010
    we start by identifying the defect
""")


def test_parse_manual_vtt_drops_transition_cues():
    segs = mod.parse_manual_vtt(_ROLLING_VTT)
    # The 10 ms cues (duration < 0.5 s) must be dropped.
    durations = [s.end_sec - s.start_sec for s in segs]
    assert all(d >= 0.5 for d in durations), f"short cue survived: {durations}"


def test_parse_manual_vtt_extracts_last_line():
    segs = mod.parse_manual_vtt(_ROLLING_VTT)
    texts = [s.text for s in segs]
    # First long cue → only its last non-empty line.
    assert "hello I'm sharing a case of hernia repair" in texts
    # Second long cue → only the second line (new content).
    assert "we start by identifying the defect" in texts
    # No line that starts with "hello" AND contains "we start" in a single text.
    assert not any("hello" in t and "we start" in t for t in texts)


# ---------------------------------------------------------------------------
# parse_asr_vtt
# ---------------------------------------------------------------------------

_CLEAN_VTT = textwrap.dedent("""\
    WEBVTT

    00:00:00.720 --> 00:00:05.760
    hi friends this video demonstrates a tep repair

    00:00:06.400 --> 00:00:11.120
    this is an elderly gentleman with a bilateral hernia

    00:00:11.120 --> 00:00:17.760
    the posterior rectus sheath is identified first
""")


def test_parse_asr_vtt_clean():
    segs = mod.parse_asr_vtt(_CLEAN_VTT)
    assert len(segs) == 3
    assert segs[0].text == "hi friends this video demonstrates a tep repair"
    assert segs[1].start_sec == pytest.approx(6.4)
    assert segs[2].end_sec == pytest.approx(17.76)


# ---------------------------------------------------------------------------
# load_vtt_segments — empty / header-only
# ---------------------------------------------------------------------------


def test_load_vtt_empty(tmp_path: Path):
    vtt = tmp_path / "empty.en.vtt"
    vtt.write_text("WEBVTT\n\n", encoding="utf-8")
    assert mod.load_vtt_segments(vtt, is_manual=False) == []


def test_load_vtt_missing(tmp_path: Path):
    assert mod.load_vtt_segments(tmp_path / "nonexistent.vtt", is_manual=False) == []


# ---------------------------------------------------------------------------
# merge_segments_into_chunks
# ---------------------------------------------------------------------------

def _make_segs(n: int, duration: float, text: str = "word " * 10) -> list[mod.RawSegment]:
    segs = []
    t = 0.0
    for _ in range(n):
        segs.append(mod.RawSegment(start_sec=t, end_sec=t + duration, text=text.strip()))
        t += duration
    return segs


def test_merge_basic_60s():
    # 10 × 8 s = 80 s total; target=60, max=90 → emitted as 1 chunk (80 < 90)
    segs = _make_segs(10, 8.0, "word " * 6)  # 60 words per chunk
    chunks = mod.merge_segments_into_chunks(
        segs, url="u", procedure="hernia", quality=1.0,
        target_sec=60.0, max_sec=90.0, min_words=30,
    )
    assert len(chunks) == 1
    assert chunks[0].end_sec == pytest.approx(80.0)


def test_merge_forced_split_at_max():
    # 13 × 8 s = 104 s; max=90 → must produce at least 2 chunks
    segs = _make_segs(13, 8.0, "word " * 6)
    chunks = mod.merge_segments_into_chunks(
        segs, url="u", procedure="hernia", quality=1.0,
        target_sec=60.0, max_sec=90.0, min_words=30,
    )
    assert len(chunks) >= 2


def test_merge_respects_target_duration():
    # 20 × 5 s = 100 s; target=60 → expect 2 chunks (each ~60 s)
    segs = _make_segs(20, 5.0, "word " * 4)
    chunks = mod.merge_segments_into_chunks(
        segs, url="u", procedure="p", quality=1.0,
        target_sec=60.0, max_sec=90.0, min_words=10,
    )
    assert len(chunks) >= 1
    for c in chunks:
        assert c.end_sec - c.start_sec <= 90.0


def test_merge_tail_merged_into_prior_chunk():
    # Main chunk (10 × 8 s = 80 s) + tiny tail (1 × 2 s, few words)
    segs = _make_segs(10, 8.0, "word " * 6) + [mod.RawSegment(80.0, 82.0, "few words")]
    chunks = mod.merge_segments_into_chunks(
        segs, url="u", procedure="p", quality=1.0,
        target_sec=60.0, max_sec=90.0, min_words=30,
    )
    # Tail (2 words) merges into the last chunk → end_sec extends.
    assert chunks[-1].end_sec == pytest.approx(82.0)
    assert "few words" in chunks[-1].transcript


def test_merge_tail_drop_when_no_prior_chunk():
    # Only 2 segments totalling 10 s with very few words — below min_words=30
    segs = [
        mod.RawSegment(0.0, 5.0, "short"),
        mod.RawSegment(5.0, 10.0, "clip"),
    ]
    chunks = mod.merge_segments_into_chunks(
        segs, url="u", procedure="p", quality=1.0,
        target_sec=60.0, max_sec=90.0, min_words=30,
    )
    assert chunks == []


def test_merge_empty_segments():
    chunks = mod.merge_segments_into_chunks(
        [], url="u", procedure="p", quality=1.0,
        target_sec=60.0, max_sec=90.0, min_words=30,
    )
    assert chunks == []


# ---------------------------------------------------------------------------
# load_vad_audit
# ---------------------------------------------------------------------------


def test_load_vad_audit(tmp_path: Path):
    audit = tmp_path / "vad_audit.jsonl"
    # Simulate the ../../ prefix pattern used by the real VAD audit.
    base = "/nfs/data8/jingpei/vitagent/SurgAgentGym/scripts/knowledge_base"
    rows = [
        {"asr_output_path": f"{base}/../../raw_data/vids/a.asr.en.vtt", "low_value_caption": False},
        {"asr_output_path": f"{base}/../../raw_data/vids/b.asr.en.vtt", "low_value_caption": True},
        {"asr_output_path": f"{base}/../../raw_data/vids/c.asr.en.vtt", "low_value_caption": False},
    ]
    audit.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    result = mod.load_vad_audit(audit)
    assert len(result) == 3

    import os
    key_a = os.path.normpath(f"{base}/../../raw_data/vids/a.asr.en.vtt")
    key_b = os.path.normpath(f"{base}/../../raw_data/vids/b.asr.en.vtt")
    assert result[key_a] is True
    assert result[key_b] is False


# ---------------------------------------------------------------------------
# process_gensurgery (dry-run)
# ---------------------------------------------------------------------------


def _write_asr_vtt(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_process_gensurgery_dry_run(tmp_path: Path):
    # Set up a minimal GenSurgery directory.
    gs_dir = tmp_path / "gensurgery"
    vids = gs_dir / "videos" / "hernia"
    vids.mkdir(parents=True)

    # One video with manual VTT (good quality, used unconditionally).
    vid_a = vids / "abc.Hernia_Tutorial.mkv"
    vid_a.write_bytes(b"v")
    manual = mod.manual_subtitle_path(vid_a)
    manual.write_text(_CLEAN_VTT, encoding="utf-8")

    # One video with ASR VTT that passes the audit.
    vid_b = vids / "def.Another_Hernia.mkv"
    vid_b.write_bytes(b"v")
    asr = mod.asr_subtitle_path(vid_b)
    asr.write_text(_CLEAN_VTT, encoding="utf-8")

    # One video with ASR VTT that fails the audit (silent).
    vid_c = vids / "ghi.Silent_Op.mkv"
    vid_c.write_bytes(b"v")
    asr_c = mod.asr_subtitle_path(vid_c)
    asr_c.write_text("WEBVTT\n\nyou\nyou", encoding="utf-8")

    # Build VAD audit covering both ASR VTTs.
    import os
    audit_rows = [
        {"asr_output_path": os.path.normpath(str(asr)), "low_value_caption": False},
        {"asr_output_path": os.path.normpath(str(asr_c)), "low_value_caption": True},
    ]
    audit_path = gs_dir / "vad_audit_2026-01-01.jsonl"
    audit_path.write_text(
        "\n".join(json.dumps(r) for r in audit_rows), encoding="utf-8"
    )

    chunks, stats = mod.process_gensurgery(
        gs_dir,
        data_root=gs_dir.parent,
        target_sec=5.0,
        max_sec=20.0,
        min_words=3,
        limit=None,
        dry_run=True,
    )

    assert stats["manual_vtt_used"] == 1
    assert stats["asr_vtt_used"] == 1
    assert len(chunks) > 0
    # vid_c should not contribute any chunks (low_value_caption=True → skipped).
    all_urls = {c.url for c in chunks}
    assert not any("ghi" in u for u in all_urls)
    # Output dir should not be created in dry_run mode.


# ---------------------------------------------------------------------------
# process_surglavi (dry-run)
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_process_surglavi_dry_run(tmp_path: Path):
    sl_dir = tmp_path / "surglavi_data"
    ide = sl_dir / "ide_exports"

    # 3 videos
    video_rows = [
        {"video_id": "1", "name": "hash_a", "title": "Lap Hernia", "url": "https://youtube.com/watch?v=aaa", "procedure_type": "hernia", "specialty": "general"},
        {"video_id": "2", "name": "hash_b", "title": "Chole", "url": "https://youtube.com/watch?v=bbb", "procedure_type": "cholecystectomy", "specialty": "general"},
        {"video_id": "3", "name": "hash_c", "title": "Append", "url": "https://youtube.com/watch?v=ccc", "procedure_type": "appendectomy", "specialty": "general"},
    ]
    _write_csv(ide / "videos.csv", video_rows)

    # 5 captions per video (fine level, is_surgical_content=1, is_descriptive=1)
    caption_rows = []
    cid = 1
    for vname in ("hash_a", "hash_b", "hash_c"):
        for i in range(5):
            caption_rows.append({
                "caption_id": str(cid),
                "video_id": str(cid),
                "video_name": vname,
                "level_id": "1",
                "raw_narration": "raw text",
                "start_time": str(i * 20.0),
                "end_time": str(i * 20.0 + 18.0),
                "duration": "18.0",
                "is_surgical_content": "1",
                "is_descriptive": "1",
                "caption": f"This is segment {i} of the procedure demonstrating the technique",
            })
            cid += 1
    _write_csv(ide / "captions.csv", caption_rows)

    chunks, stats = mod.process_surglavi(
        sl_dir,
        min_words=5,
        limit=None,
        dry_run=True,
    )

    assert stats["total_videos"] == 3
    assert stats["skipped_no_video_meta"] == 0
    assert len(chunks) > 0
    # Each caption row with enough words becomes its own chunk.
    assert len(chunks) == 15  # 3 videos × 5 captions each


def test_process_surglavi_filters_non_descriptive(tmp_path: Path):
    sl_dir = tmp_path / "surglavi_data"
    ide = sl_dir / "ide_exports"

    _write_csv(ide / "videos.csv", [
        {"video_id": "1", "name": "hash_a", "title": "T", "url": "https://youtube.com/watch?v=x", "procedure_type": "hernia", "specialty": "general"},
    ])

    caption_rows = [
        # This one passes all filters
        {"caption_id": "1", "video_id": "1", "video_name": "hash_a", "level_id": "1",
         "raw_narration": "r", "start_time": "0", "end_time": "15", "duration": "15",
         "is_surgical_content": "1", "is_descriptive": "1",
         "caption": "we now identify the hernia sac and reduce the contents carefully"},
        # is_descriptive=0 → should be excluded
        {"caption_id": "2", "video_id": "1", "video_name": "hash_a", "level_id": "1",
         "raw_narration": "r", "start_time": "15", "end_time": "30", "duration": "15",
         "is_surgical_content": "1", "is_descriptive": "0",
         "caption": "non descriptive text here"},
        # level_id=2 → should be excluded
        {"caption_id": "3", "video_id": "1", "video_name": "hash_a", "level_id": "2",
         "raw_narration": "r", "start_time": "30", "end_time": "45", "duration": "15",
         "is_surgical_content": "1", "is_descriptive": "1",
         "caption": "mid level text should be excluded"},
    ]
    _write_csv(ide / "captions.csv", caption_rows)

    chunks, _ = mod.process_surglavi(
        sl_dir,
        min_words=5,
        limit=None,
        dry_run=True,
    )
    # Only the first caption passes — "non descriptive" and "mid level" excluded.
    combined = " ".join(c.transcript for c in chunks)
    assert "non descriptive" not in combined
    assert "mid level" not in combined


# ---------------------------------------------------------------------------
# chunk_to_dict schema
# ---------------------------------------------------------------------------


def test_chunk_to_dict_schema():
    chunk = mod.Chunk(
        url="https://youtube.com/watch?v=xyz",
        start_sec=10.5,
        end_sec=72.3,
        transcript="surgeon now identifies the cystic duct",
        procedure="cholecystectomy",
        phase=[],
        quality=0.8,
    )
    d = mod.chunk_to_dict(chunk)
    required_keys = {"url", "start_sec", "end_sec", "transcript", "frame_ids", "procedure", "phase", "quality"}
    assert required_keys.issubset(d.keys())
    assert d["frame_ids"] == []
    assert d["start_sec"] == pytest.approx(10.5)
    assert d["procedure"] == "cholecystectomy"
