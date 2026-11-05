from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from scripts.knowledge_base import transcribe_gensurgery_missing_subtitles as mod


class _FakeSegment:
    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


class _FakeModel:
    def transcribe(self, audio_path: str, **kwargs: object):  # noqa: ANN003
        del audio_path, kwargs
        segments = [
            _FakeSegment(0.0, 1.2, "Hello from ASR."),
            _FakeSegment(1.2, 2.4, "  "),
            _FakeSegment(2.4, 4.0, "Second line."),
        ]
        return iter(segments), {"language": "en"}


class _RetryingFakeModel:
    def __init__(self, first_text: str, second_text: str) -> None:
        self.calls: list[bool] = []
        self.first_text = first_text
        self.second_text = second_text

    def transcribe(self, audio_path: str, **kwargs: object):  # noqa: ANN003
        del audio_path
        vad_filter = bool(kwargs["vad_filter"])
        self.calls.append(vad_filter)
        text = self.first_text if len(self.calls) == 1 else self.second_text
        segments = [_FakeSegment(0.0, 1.0, text)]
        return iter(segments), {"language": "en"}


def _args(tmp_path: Path, videos_dir: Path | None = None) -> Namespace:
    return Namespace(
        videos_dir=str(videos_dir or (tmp_path / "videos")),
        stats_file=str(tmp_path / "asr_stats.json"),
        vad_report_file=str(tmp_path / "vad_filtered_videos.jsonl"),
        audit_existing_asr=False,
        audit_report_file=str(tmp_path / "vad_audit_existing_asr.jsonl"),
        model="large-v3",
        device="cuda",
        compute_type="float16",
        language="en",
        beam_size=5,
        vad_filter=True,
        only_missing=True,
        overwrite_asr=False,
        count_only=False,
    )


def test_should_process_video_selection(tmp_path: Path):
    video = tmp_path / "case.mp4"
    video.write_bytes(b"video")

    process, reason = mod.should_process_video(video, only_missing=True, overwrite_asr=False)
    assert process is True
    assert reason == "process"

    mod.manual_subtitle_path(video).write_text("WEBVTT\n", encoding="utf-8")
    process, reason = mod.should_process_video(video, only_missing=True, overwrite_asr=False)
    assert process is False
    assert reason == "manual_vtt_present"

    process, reason = mod.should_process_video(video, only_missing=False, overwrite_asr=False)
    assert process is True
    assert reason == "process"

    mod.manual_subtitle_path(video).unlink()
    mod.asr_subtitle_path(video).write_text("WEBVTT\n", encoding="utf-8")
    process, reason = mod.should_process_video(video, only_missing=True, overwrite_asr=False)
    assert process is False
    assert reason == "skipped_existing_asr"

    process, reason = mod.should_process_video(video, only_missing=True, overwrite_asr=True)
    assert process is True
    assert reason == "process"


def test_write_webvtt_formats_and_drops_blank_segments(tmp_path: Path):
    out_path = tmp_path / "draft.asr.en.vtt"
    count = mod.write_webvtt(
        out_path,
        [
            mod.SubtitleSegment(0.0, 1.234, " first line "),
            mod.SubtitleSegment(1.234, 2.0, "   "),
            mod.SubtitleSegment(62.5, 63.0, "second\nline"),
        ],
    )

    assert count == 2
    text = out_path.read_text(encoding="utf-8")
    assert text.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.234" in text
    assert "00:01:02.500 --> 00:01:03.000" in text
    assert "first line" in text
    assert "second line" in text


def test_subtitle_file_has_cues(tmp_path: Path):
    empty_vtt = tmp_path / "empty.asr.en.vtt"
    empty_vtt.write_text("WEBVTT\n\n", encoding="utf-8")
    assert mod.subtitle_file_has_cues(empty_vtt) is False

    filled_vtt = tmp_path / "filled.asr.en.vtt"
    filled_vtt.write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nhello\n\n",
        encoding="utf-8",
    )
    assert mod.subtitle_file_has_cues(filled_vtt) is True


def test_analyze_subtitle_file_flags_repetitive_low_value_caption(tmp_path: Path):
    low_value = tmp_path / "low_value.asr.en.vtt"
    low_value.write_text(
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.000\nyou\n\n"
        "00:00:01.000 --> 00:00:02.000\nyou\n\n"
        "00:00:02.000 --> 00:00:03.000\nyou\n\n"
        "00:00:03.000 --> 00:00:04.000\nyou\n\n"
        "00:00:04.000 --> 00:00:05.000\nyou\n\n",
        encoding="utf-8",
    )

    metrics = mod.analyze_subtitle_file(low_value)

    assert metrics["cue_count"] == 5
    assert metrics["low_value_caption"] is True
    assert "dominant_text_repeated" in metrics["reasons"]
    assert "very_short_lines" in metrics["reasons"]
    assert metrics["dominant_text"] == "you"


def test_run_generates_asr_vtt_and_stats(tmp_path: Path, monkeypatch):
    videos_dir = tmp_path / "videos"
    category_dir = videos_dir / "colon_cancer"
    category_dir.mkdir(parents=True)

    missing_video = category_dir / "abc.CaseOne.mkv"
    missing_video.write_bytes(b"video")

    manual_video = category_dir / "def.CaseTwo.mp4"
    manual_video.write_bytes(b"video")
    manual_subtitle = mod.manual_subtitle_path(manual_video)
    manual_subtitle.write_text("WEBVTT\n\n", encoding="utf-8")

    existing_asr_video = category_dir / "ghi.CaseThree.webm"
    existing_asr_video.write_bytes(b"video")
    mod.asr_subtitle_path(existing_asr_video).write_text("WEBVTT\n\n", encoding="utf-8")

    monkeypatch.setattr(mod, "_resolve_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mod, "_resolve_ffprobe", lambda _ffmpeg_bin=None: "/usr/bin/ffprobe")
    monkeypatch.setattr(mod, "video_has_audio_stream", lambda video_path, ffprobe_bin: True)

    def _fake_extract(video_path: Path, wav_path: Path, ffmpeg_bin: str) -> None:
        del video_path, ffmpeg_bin
        wav_path.write_bytes(b"wav")

    monkeypatch.setattr(mod, "extract_audio_to_wav", _fake_extract)
    monkeypatch.setattr(mod, "load_whisper_model", lambda *args: _FakeModel())

    args = _args(tmp_path, videos_dir=videos_dir)
    stats_path = mod.run(args)

    output_text = mod.asr_subtitle_path(missing_video).read_text(encoding="utf-8")
    assert "WEBVTT" in output_text
    assert "Hello from ASR." in output_text
    assert not mod.asr_subtitle_path(manual_video).exists()

    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    assert payload["totals"]["videos_seen"] == 3
    assert payload["totals"]["manual_vtt_present"] == 1
    assert payload["totals"]["existing_asr_vtt"] == 1
    assert payload["totals"]["existing_empty_asr_vtt"] == 1
    assert payload["totals"]["no_audio_stream"] == 0
    assert payload["totals"]["vad_filtered_first_pass"] == 0
    assert payload["totals"]["recovered_without_vad"] == 0
    assert payload["totals"]["empty_transcript"] == 0
    assert payload["totals"]["asr_written"] == 1
    assert payload["totals"]["skipped_existing_asr"] == 1
    assert payload["totals"]["failed"] == 0
    assert payload["vad_report_file"] is None

    category_stats = payload["categories"]["colon_cancer"]
    assert category_stats["videos_seen"] == 3
    assert category_stats["manual_vtt_present"] == 1
    assert category_stats["existing_asr_vtt"] == 1
    assert category_stats["existing_empty_asr_vtt"] == 1
    assert category_stats["no_audio_stream"] == 0
    assert category_stats["vad_filtered_first_pass"] == 0
    assert category_stats["recovered_without_vad"] == 0
    assert category_stats["empty_transcript"] == 0
    assert category_stats["asr_written"] == 1
    assert category_stats["skipped_existing_asr"] == 1
    assert category_stats["failed"] == 0


def test_run_records_failures(tmp_path: Path, monkeypatch):
    videos_dir = tmp_path / "videos"
    category_dir = videos_dir / "hernia"
    category_dir.mkdir(parents=True)
    broken_video = category_dir / "zzz.Broken.mkv"
    broken_video.write_bytes(b"video")

    monkeypatch.setattr(mod, "_resolve_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mod, "_resolve_ffprobe", lambda _ffmpeg_bin=None: "/usr/bin/ffprobe")
    monkeypatch.setattr(mod, "video_has_audio_stream", lambda video_path, ffprobe_bin: True)

    def _boom(video_path: Path, wav_path: Path, ffmpeg_bin: str) -> None:
        del video_path, wav_path, ffmpeg_bin
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "extract_audio_to_wav", _boom)
    monkeypatch.setattr(mod, "load_whisper_model", lambda *args: _FakeModel())

    stats_path = mod.run(_args(tmp_path, videos_dir=videos_dir))
    payload = json.loads(stats_path.read_text(encoding="utf-8"))

    assert payload["totals"]["failed"] == 1
    failures = payload["categories"]["hernia"]["sample_failures"]
    assert failures
    assert failures[0]["error"] == "boom"


def test_run_skips_videos_without_audio_stream(tmp_path: Path, monkeypatch):
    videos_dir = tmp_path / "videos"
    category_dir = videos_dir / "robotic_chole"
    category_dir.mkdir(parents=True)
    silent_video = category_dir / "silent_case.mkv"
    silent_video.write_bytes(b"video")

    monkeypatch.setattr(mod, "_resolve_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mod, "_resolve_ffprobe", lambda _ffmpeg_bin=None: "/usr/bin/ffprobe")
    monkeypatch.setattr(mod, "video_has_audio_stream", lambda video_path, ffprobe_bin: False)
    monkeypatch.setattr(
        mod,
        "load_whisper_model",
        lambda *args: (_ for _ in ()).throw(AssertionError("model should not load")),
    )
    monkeypatch.setattr(
        mod,
        "extract_audio_to_wav",
        lambda *args: (_ for _ in ()).throw(AssertionError("audio extraction should not run")),
    )

    stats_path = mod.run(_args(tmp_path, videos_dir=videos_dir))
    payload = json.loads(stats_path.read_text(encoding="utf-8"))

    assert payload["totals"]["videos_seen"] == 1
    assert payload["totals"]["eligible_for_processing"] == 1
    assert payload["totals"]["no_audio_stream"] == 1
    assert payload["totals"]["vad_filtered_first_pass"] == 0
    assert payload["totals"]["recovered_without_vad"] == 0
    assert payload["totals"]["empty_transcript"] == 0
    assert payload["totals"]["asr_written"] == 0
    assert payload["totals"]["failed"] == 0
    assert not mod.asr_subtitle_path(silent_video).exists()


def test_run_retries_without_vad_when_first_pass_is_empty(tmp_path: Path, monkeypatch):
    videos_dir = tmp_path / "videos"
    category_dir = videos_dir / "robotic_chole"
    category_dir.mkdir(parents=True)
    video = category_dir / "retry_case.mkv"
    video.write_bytes(b"video")

    monkeypatch.setattr(mod, "_resolve_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mod, "_resolve_ffprobe", lambda _ffmpeg_bin=None: "/usr/bin/ffprobe")
    monkeypatch.setattr(mod, "video_has_audio_stream", lambda video_path, ffprobe_bin: True)

    def _fake_extract(video_path: Path, wav_path: Path, ffmpeg_bin: str) -> None:
        del video_path, ffmpeg_bin
        wav_path.write_bytes(b"wav")

    retry_model = _RetryingFakeModel(first_text="   ", second_text="Recovered speech.")
    monkeypatch.setattr(mod, "extract_audio_to_wav", _fake_extract)
    monkeypatch.setattr(mod, "load_whisper_model", lambda *args: retry_model)

    stats_path = mod.run(_args(tmp_path, videos_dir=videos_dir))
    payload = json.loads(stats_path.read_text(encoding="utf-8"))

    assert retry_model.calls == [True, False]
    assert payload["totals"]["vad_filtered_first_pass"] == 1
    assert payload["totals"]["recovered_without_vad"] == 1
    assert payload["totals"]["empty_transcript"] == 0
    assert payload["totals"]["asr_written"] == 1
    assert "Recovered speech." in mod.asr_subtitle_path(video).read_text(encoding="utf-8")
    report_path = Path(payload["vad_report_file"])
    assert report_path.exists()
    report_rows = [json.loads(line) for line in report_path.read_text(encoding="utf-8").splitlines()]
    assert len(report_rows) == 1
    assert report_rows[0]["video_path"] == str(video)
    assert report_rows[0]["recovered_without_vad"] is True
    assert report_rows[0]["retry_without_vad_cues"] == 1
    assert report_rows[0]["status"] == "recovered_without_vad"


def test_run_deletes_empty_transcript_when_both_attempts_are_empty(tmp_path: Path, monkeypatch):
    videos_dir = tmp_path / "videos"
    category_dir = videos_dir / "robotic_chole"
    category_dir.mkdir(parents=True)
    video = category_dir / "empty_case.mkv"
    video.write_bytes(b"video")

    monkeypatch.setattr(mod, "_resolve_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mod, "_resolve_ffprobe", lambda _ffmpeg_bin=None: "/usr/bin/ffprobe")
    monkeypatch.setattr(mod, "video_has_audio_stream", lambda video_path, ffprobe_bin: True)

    def _fake_extract(video_path: Path, wav_path: Path, ffmpeg_bin: str) -> None:
        del video_path, ffmpeg_bin
        wav_path.write_bytes(b"wav")

    empty_model = _RetryingFakeModel(first_text="   ", second_text="   ")
    monkeypatch.setattr(mod, "extract_audio_to_wav", _fake_extract)
    monkeypatch.setattr(mod, "load_whisper_model", lambda *args: empty_model)

    stats_path = mod.run(_args(tmp_path, videos_dir=videos_dir))
    payload = json.loads(stats_path.read_text(encoding="utf-8"))

    assert empty_model.calls == [True, False]
    assert payload["totals"]["vad_filtered_first_pass"] == 1
    assert payload["totals"]["recovered_without_vad"] == 0
    assert payload["totals"]["empty_transcript"] == 1
    assert payload["totals"]["asr_written"] == 0
    failures = payload["categories"]["robotic_chole"]["sample_failures"]
    assert failures
    assert failures[0]["error"] == "empty_transcript"
    assert not mod.asr_subtitle_path(video).exists()
    report_path = Path(payload["vad_report_file"])
    assert report_path.exists()
    report_rows = [json.loads(line) for line in report_path.read_text(encoding="utf-8").splitlines()]
    assert len(report_rows) == 1
    assert report_rows[0]["video_path"] == str(video)
    assert report_rows[0]["recovered_without_vad"] is False
    assert report_rows[0]["retry_without_vad_cues"] == 0
    assert report_rows[0]["status"] == "still_empty_without_vad"


def test_run_audit_existing_asr_reports_vad_pass_and_low_value_caption(
    tmp_path: Path,
    monkeypatch,
):
    videos_dir = tmp_path / "videos"
    category_dir = videos_dir / "cholestectomy"
    category_dir.mkdir(parents=True)

    pass_video = category_dir / "pass_case.mkv"
    pass_video.write_bytes(b"video")
    mod.asr_subtitle_path(pass_video).write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nCareful dissection starts here.\n\n",
        encoding="utf-8",
    )

    fail_video = category_dir / "fail_case.mkv"
    fail_video.write_bytes(b"video")
    mod.asr_subtitle_path(fail_video).write_text(
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.000\nyou\n\n"
        "00:00:01.000 --> 00:00:02.000\nyou\n\n"
        "00:00:02.000 --> 00:00:03.000\nyou\n\n"
        "00:00:03.000 --> 00:00:04.000\nyou\n\n"
        "00:00:04.000 --> 00:00:05.000\nyou\n\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(mod, "_resolve_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mod, "_resolve_ffprobe", lambda _ffmpeg_bin=None: "/usr/bin/ffprobe")
    monkeypatch.setattr(mod, "video_has_audio_stream", lambda video_path, ffprobe_bin: True)

    def _fake_extract(video_path: Path, wav_path: Path, ffmpeg_bin: str) -> None:
        del video_path, ffmpeg_bin
        wav_path.write_bytes(b"wav")

    def _fake_transcribe(
        model: object,
        audio_path: Path,
        *,
        language: str,
        beam_size: int,
        vad_filter: bool,
    ) -> list[mod.SubtitleSegment]:
        del model, language, beam_size
        assert vad_filter is True
        if "pass_case" in audio_path.name:
            return [mod.SubtitleSegment(0.0, 1.0, "Valid speech here.")]
        return [mod.SubtitleSegment(0.0, 1.0, "   ")]

    monkeypatch.setattr(mod, "extract_audio_to_wav", _fake_extract)
    monkeypatch.setattr(mod, "load_whisper_model", lambda *args: object())
    monkeypatch.setattr(mod, "transcribe_audio", _fake_transcribe)

    args = _args(tmp_path, videos_dir=videos_dir)
    args.audit_existing_asr = True
    stats_path = mod.run(args)
    payload = json.loads(stats_path.read_text(encoding="utf-8"))

    assert payload["mode"] == "audit_existing_asr"
    assert payload["totals"]["existing_asr_videos"] == 2
    assert payload["totals"]["audited"] == 2
    assert payload["totals"]["vad_passed"] == 1
    assert payload["totals"]["vad_failed"] == 1
    assert payload["totals"]["vad_failed_existing_low_value"] == 1
    assert payload["totals"]["vad_failed_existing_not_low_value"] == 0

    report_path = Path(payload["audit_report_file"])
    rows = [json.loads(line) for line in report_path.read_text(encoding="utf-8").splitlines()]
    rows_by_name = {Path(row["video_path"]).name: row for row in rows}
    assert rows_by_name["pass_case.mkv"]["vad_passed"] is True
    assert rows_by_name["pass_case.mkv"]["valuable_audio_track"] is True
    assert rows_by_name["fail_case.mkv"]["vad_passed"] is False
    assert rows_by_name["fail_case.mkv"]["low_value_caption"] is True
    assert rows_by_name["fail_case.mkv"]["vad_filter_likely_helpful"] is True
