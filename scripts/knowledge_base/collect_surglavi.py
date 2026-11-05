"""Download filtered SurgLaVi videos from YouTube.

Reads videos.csv + captions.csv from the SurgLaVi dataset, filters to
level_id=1 / is_surgical_content=1 / is_descriptive=1, organises URLs into
per-procedure txt files, then downloads with yt-dlp.

On first run the txt files are generated automatically.  On subsequent runs
they are reused as-is (preserving any pending checkpoints written by
--stop-on-auth-error).  Pass --regenerate-urls to force a rebuild.
"""

import argparse
import csv
import importlib.util
import json
import re
import shutil
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from yt_dlp import YoutubeDL


COOKIES_FROM_BROWSER_RE = re.compile(
    r"""(?x)
    (?P<name>[^+:]+)
    (?:\s*\+\s*(?P<keyring>[^:]+))?
    (?:\s*:\s*(?!:)(?P<profile>.+?))?
    (?:\s*::\s*(?P<container>.+))?
"""
)

JS_RUNTIME_ORDER = ("deno", "node", "quickjs", "bun")
AUTH_ERROR_PATTERNS = (
    "cookies are no longer valid",
    "sign in to confirm your age",
    "use --cookies-from-browser",
    "use --cookies for the authentication",
    "this video may be inappropriate for some users",
    "login required",
)
RATE_LIMIT_PATTERNS = (
    "http error 429",
    "too many requests",
    "rate limit",
)


# ---------------------------------------------------------------------------
# URL generation from SurgLaVi CSVs
# ---------------------------------------------------------------------------


def _slugify(text: str) -> str:
    """Convert procedure name to a safe filename stem."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def load_exclude_ids(exclude_ids_file: Path | None) -> set[str]:
    """Load YouTube IDs to exclude from a newline-delimited text file."""
    if not exclude_ids_file or not exclude_ids_file.exists():
        return set()
    ids: set[str] = set()
    with exclude_ids_file.open(encoding="utf-8") as f:
        for line in f:
            vid_id = line.strip()
            if vid_id and not vid_id.startswith("#"):
                ids.add(vid_id)
    return ids


def collect_gensurgery_ids(gensurgery_lists_dir: Path) -> set[str]:
    """Extract all YouTube IDs from GenSurgery URL list txt files."""
    ids: set[str] = set()
    if not gensurgery_lists_dir.exists():
        return ids
    yt_re = re.compile(r"(?:youtu\.be/|[?&]v=)([A-Za-z0-9_-]{11})")
    for txt in gensurgery_lists_dir.glob("*.txt"):
        for line in txt.read_text(encoding="utf-8").splitlines():
            m = yt_re.search(line)
            if m:
                ids.add(m.group(1))
    return ids


def generate_url_lists(
    surglavi_data_dir: Path,
    lists_dir: Path,
    exclude_ids: set[str] | None = None,
) -> int:
    """Read CSVs, filter, write one txt per procedure type. Returns total URL count."""
    videos_csv = surglavi_data_dir / "ide_exports" / "videos.csv"
    captions_csv = surglavi_data_dir / "ide_exports" / "captions.csv"

    if not videos_csv.exists():
        raise FileNotFoundError(f"videos.csv not found: {videos_csv}")
    if not captions_csv.exists():
        raise FileNotFoundError(f"captions.csv not found: {captions_csv}")

    exclude_ids = exclude_ids or set()

    # Load videos index
    videos: dict[str, dict] = {}
    with videos_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            videos[row["video_id"]] = row

    # Filter captions → unique video_ids
    filtered_ids: set[str] = set()
    with captions_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (
                row["level_id"] == "1"
                and row["is_surgical_content"] == "1"
                and row["is_descriptive"] == "1"
            ):
                filtered_ids.add(row["video_id"])

    # Group by procedure type, skipping excluded IDs
    by_procedure: dict[str, list[str]] = defaultdict(list)
    missing = excluded = 0
    for vid_id in sorted(filtered_ids):
        info = videos.get(vid_id)
        if not info or not info.get("youtube_id"):
            missing += 1
            continue
        yt_id = info["youtube_id"]
        if yt_id in exclude_ids:
            excluded += 1
            continue
        procedure = info.get("procedure_type") or "Unknown"
        url = f"https://www.youtube.com/watch?v={yt_id}"
        by_procedure[procedure].append(url)

    if missing:
        print(f"WARNING: {missing} filtered video_ids have no youtube_id — skipped")
    if excluded:
        print(f"Excluded {excluded} videos already present in GenSurgery")

    lists_dir.mkdir(parents=True, exist_ok=True)
    for old_txt in lists_dir.glob("*.txt"):
        old_txt.unlink()

    total = 0
    for procedure, urls in sorted(by_procedure.items()):
        slug = _slugify(procedure)
        txt_path = lists_dir / f"{slug}.txt"
        with txt_path.open("w", encoding="utf-8") as f:
            for url in urls:
                f.write(f"{url}\n")
        total += len(urls)

    print(
        f"Generated {len(by_procedure)} URL list files covering {total} videos "
        f"in {lists_dir}"
    )
    return total


# ---------------------------------------------------------------------------
# Helpers (shared with collect_gensurgery.py)
# ---------------------------------------------------------------------------


def resolve_path(path_str: str, script_dir: Path) -> Path:
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else script_dir / path


def with_timestamp_suffix(path: Path, stamp: str) -> Path:
    return path.with_name(f"{path.stem}_{stamp}{path.suffix}")


def load_urls(txt_path: Path) -> list[str]:
    urls: list[str] = []
    with txt_path.open(encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def unique_in_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def write_urls(path: Path, urls: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for url in urls:
            f.write(f"{url}\n")


def is_auth_error_message(message: str) -> bool:
    return any(p in message.lower() for p in AUTH_ERROR_PATTERNS)


def is_rate_limit_message(message: str) -> bool:
    return any(p in message.lower() for p in RATE_LIMIT_PATTERNS)


class YTDLPLogger:
    def __init__(self) -> None:
        self.last_error = ""

    def reset(self) -> None:
        self.last_error = ""

    def debug(self, msg: str) -> None:
        if msg:
            print(msg)

    def warning(self, msg: str) -> None:
        if msg:
            print(f"WARNING: {msg}")

    def error(self, msg: str) -> None:
        self.last_error = msg or ""
        print(f"ERROR: {msg}")


def parse_cookies_from_browser(spec: str) -> tuple[str, str | None, str | None, str | None]:
    match = COOKIES_FROM_BROWSER_RE.fullmatch(spec)
    if not match:
        raise ValueError(
            f"Invalid --cookies-from-browser value: {spec!r}. "
            "Expected BROWSER[+KEYRING][:PROFILE][::CONTAINER]."
        )
    browser, keyring, profile, container = match.group("name", "keyring", "profile", "container")
    return (browser.lower(), profile, keyring.upper() if keyring else None, container)


def parse_js_runtime_arg(values: list[str]) -> dict[str, dict[str, str]]:
    runtimes: dict[str, dict[str, str]] = {}
    for raw in values:
        runtime, path = [*raw.split(":", 1), None][:2]
        runtime = runtime.strip().lower()
        if not runtime:
            raise ValueError(f"Invalid --js-runtime value: {raw!r}")
        config: dict[str, str] = {}
        if path:
            config["path"] = path.strip()
        else:
            runtime_binary = "qjs" if runtime == "quickjs" else runtime
            runtime_path = shutil.which(runtime_binary)
            if not runtime_path:
                print(
                    f"WARNING: requested JS runtime '{runtime}' was not found in PATH."
                )
                continue
            config["path"] = runtime_path
        runtimes[runtime] = config
    return runtimes


def autodetect_js_runtimes() -> dict[str, dict[str, str]]:
    runtimes: dict[str, dict[str, str]] = {}
    for runtime in JS_RUNTIME_ORDER:
        binary = "qjs" if runtime == "quickjs" else runtime
        path = shutil.which(binary)
        if path:
            runtimes[runtime] = {"path": path}
    return runtimes


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download filtered SurgLaVi YouTube videos. "
            "URL lists are auto-generated from SurgLaVi CSVs on first run."
        )
    )
    parser.add_argument(
        "--surglavi-dir",
        default="../../SurgLaVi/SurgLaVi/data",
        help="Path to the SurgLaVi data directory containing ide_exports/",
    )
    parser.add_argument(
        "--lists-dir",
        default="../../raw_data/knowledge_base/surglavi/videos_to_download",
        help="Folder containing (or to receive) per-procedure URL txt files",
    )
    parser.add_argument(
        "--output-dir",
        default="../../raw_data/knowledge_base/surglavi/videos",
        help="Folder where videos will be saved",
    )
    parser.add_argument(
        "--stats-file",
        default="../../raw_data/knowledge_base/surglavi/download_stats.json",
        help="Where to write JSON statistics",
    )
    parser.add_argument(
        "--exclude-gensurgery-dir",
        default="../../raw_data/knowledge_base/gensurgery/videos_to_download",
        help=(
            "Folder containing GenSurgery URL txt files. YouTube IDs present there "
            "are excluded from the SurgLaVi download to avoid duplicate media. "
            "Use an empty string to disable."
        ),
    )
    parser.add_argument(
        "--regenerate-urls",
        action="store_true",
        default=False,
        help="Regenerate URL lists from CSVs even if txt files already exist",
    )
    parser.add_argument(
        "--generate-urls-only",
        action="store_true",
        default=False,
        help="Only generate URL lists; skip downloading",
    )
    parser.add_argument(
        "--cookies",
        default=None,
        help="Path to Netscape cookie file for authenticated downloads",
    )
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        help="Browser cookies spec: BROWSER[+KEYRING][:PROFILE][::CONTAINER]",
    )
    parser.add_argument(
        "--js-runtime",
        action="append",
        default=None,
        help=(
            "Enable JS runtime (repeatable): runtime or runtime:/path/to/bin. "
            "Examples: --js-runtime node, --js-runtime deno:/usr/bin/deno"
        ),
    )
    parser.add_argument(
        "--write-subs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download English subtitles when available (default: enabled)",
    )
    parser.add_argument(
        "--subs-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Download subtitles only, skip video media",
    )
    parser.add_argument(
        "--remote-component",
        action="append",
        default=None,
        help="Allow yt-dlp remote components (repeatable). Example: ejs:github",
    )
    parser.add_argument(
        "--resume-pending",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from per-category pending URL checkpoint files if present (default: enabled)",
    )
    parser.add_argument(
        "--stop-on-auth-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop on auth/cookie error and save a pending checkpoint (default: enabled)",
    )
    parser.add_argument(
        "--rate-limit-backoff",
        type=float,
        default=60.0,
        help="Seconds to sleep after a 429 error (default: 60.0)",
    )
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=3,
        help="Retries per URL after a rate-limit error (default: 3)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    script_dir = Path(__file__).resolve().parent

    if args.subs_only and not args.write_subs:
        raise ValueError("--subs-only requires subtitle downloading; remove --no-write-subs")

    surglavi_dir = resolve_path(args.surglavi_dir, script_dir)
    lists_dir = resolve_path(args.lists_dir, script_dir)
    output_dir = resolve_path(args.output_dir, script_dir)
    created_at = datetime.now(timezone.utc)
    stats_path = with_timestamp_suffix(
        resolve_path(args.stats_file, script_dir),
        created_at.strftime("%Y%m%d_%H%M%S"),
    )

    # Exclude GenSurgery-overlap IDs from downloads; canonical SurgLaVi can
    # still see local copies via symlinks under raw_data/knowledge_base/surglavi/videos.
    exclude_ids: set[str] = set()
    if args.exclude_gensurgery_dir:
        gensurgery_lists_dir = resolve_path(args.exclude_gensurgery_dir, script_dir)
        exclude_ids = collect_gensurgery_ids(gensurgery_lists_dir)
        if exclude_ids:
            print(f"Loaded {len(exclude_ids)} GenSurgery IDs to exclude from {gensurgery_lists_dir}")
        else:
            print(f"WARNING: no GenSurgery IDs found in {gensurgery_lists_dir}")

    # Generate URL lists if needed
    existing_txts = sorted(lists_dir.glob("*.txt")) if lists_dir.exists() else []
    if not existing_txts or args.regenerate_urls:
        generate_url_lists(surglavi_dir, lists_dir, exclude_ids=exclude_ids)
    else:
        print(f"Found {len(existing_txts)} existing URL list files in {lists_dir} — skipping generation")
        print("  (pass --regenerate-urls to rebuild from CSVs)")

    if args.generate_urls_only:
        return

    txt_files = sorted(p for p in lists_dir.glob("*.txt") if p.is_file())
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {lists_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    yt_dlp_ejs_installed = importlib.util.find_spec("yt_dlp_ejs") is not None

    if args.js_runtime:
        js_runtimes = parse_js_runtime_arg(args.js_runtime)
        if not js_runtimes:
            print("WARNING: no requested JS runtime is available.")
    else:
        js_runtimes = autodetect_js_runtimes()
        if not js_runtimes:
            print("WARNING: no JS runtime detected (deno/node/quickjs/bun).")

    remote_components = list(args.remote_component or [])
    if not remote_components and not yt_dlp_ejs_installed:
        remote_components = ["ejs:github"]
        print("INFO: yt_dlp_ejs not installed; enabling fallback remote component: ejs:github")

    all_stats: dict[str, dict] = {}
    totals = {
        "files": 0,
        "listed_urls": 0,
        "unique_urls": 0,
        "ok_or_skipped": 0,
        "failed": 0,
        "new_archive_entries": 0,
    }
    stopped_due_to_auth_error = False
    auth_stop_category = auth_stop_url = auth_stop_message = ""

    for txt_file in txt_files:
        category = txt_file.stem
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        archive_file = (
            category_dir / ".subtitle_download_archive.txt"
            if args.subs_only
            else category_dir / ".download_archive.txt"
        )
        pending_file = category_dir / "_pending_urls_after_auth_error.txt"

        list_source = pending_file if args.resume_pending and pending_file.exists() else txt_file
        used_pending_checkpoint = list_source == pending_file

        urls = load_urls(list_source)
        unique_urls = unique_in_order(urls)
        listed_count = len(urls)
        unique_count = len(unique_urls)

        print(
            f"\n[{category}] listed={listed_count}, unique={unique_count}, "
            f"source={list_source.name}"
        )

        before_archive_count = count_nonempty_lines(archive_file)

        ydl_opts: dict = {
            "outtmpl": str(category_dir / "%(id)s.%(title)s.%(ext)s"),
            "noplaylist": True,
            "ignoreerrors": False,
            "restrictfilenames": True,
            "download_archive": str(archive_file),
            "continuedl": True,
            "retries": 10,
            "fragment_retries": 10,
            "file_access_retries": 3,
        }

        if args.write_subs:
            ydl_opts["writesubtitles"] = True
            ydl_opts["writeautomaticsub"] = True
            ydl_opts["subtitleslangs"] = ["en"]

        if args.subs_only:
            ydl_opts["skip_download"] = True

        if args.cookies:
            ydl_opts["cookiefile"] = str(Path(args.cookies).expanduser())

        if args.cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = parse_cookies_from_browser(args.cookies_from_browser)

        if js_runtimes:
            ydl_opts["js_runtimes"] = js_runtimes
        if remote_components:
            ydl_opts["remote_components"] = remote_components

        ydl_logger = YTDLPLogger()
        ydl_opts["logger"] = ydl_logger
        ok_or_skipped = failed = 0
        failures: list[dict[str, str]] = []
        auth_error_found = False
        auth_error_url = auth_error_message = ""

        with YoutubeDL(ydl_opts) as ydl:
            for idx, url in enumerate(unique_urls, start=1):
                print(f"[{category}] ({idx}/{unique_count}) {url}")
                attempts = 0
                while True:
                    ydl_logger.reset()
                    attempts += 1
                    try:
                        result_code = ydl.download([url])
                        if result_code == 0:
                            ok_or_skipped += 1
                            break
                        error_message = ydl_logger.last_error or f"yt-dlp exit code {result_code}"
                        if is_rate_limit_message(error_message) and attempts <= args.rate_limit_retries:
                            print(
                                f"[{category}] Rate limit on attempt {attempts}. "
                                f"Sleeping {args.rate_limit_backoff:.1f}s, then retrying."
                            )
                            time.sleep(args.rate_limit_backoff)
                            continue
                        failed += 1
                        failures.append({"url": url, "error": error_message})
                        break
                    except Exception as exc:  # noqa: BLE001
                        error_message = str(exc)
                        if is_rate_limit_message(error_message) and attempts <= args.rate_limit_retries:
                            print(
                                f"[{category}] Rate limit on attempt {attempts}. "
                                f"Sleeping {args.rate_limit_backoff:.1f}s, then retrying."
                            )
                            time.sleep(args.rate_limit_backoff)
                            continue
                        failed += 1
                        failures.append({"url": url, "error": error_message})
                        if args.stop_on_auth_error and is_auth_error_message(error_message):
                            auth_error_found = True
                            auth_error_url = url
                            auth_error_message = error_message
                            remaining_urls = unique_urls[idx - 1 :]
                            write_urls(pending_file, remaining_urls)
                            print(
                                f"[{category}] AUTH ERROR detected. "
                                f"Saved {len(remaining_urls)} pending URLs to {pending_file}"
                            )
                        break
                if auth_error_found:
                    break

        after_archive_count = count_nonempty_lines(archive_file)
        new_archive_entries = max(0, after_archive_count - before_archive_count)

        if not auth_error_found and pending_file.exists():
            pending_file.unlink()

        all_stats[category] = {
            "txt_file": str(txt_file),
            "list_source": str(list_source),
            "used_pending_checkpoint": used_pending_checkpoint,
            "output_dir": str(category_dir),
            "subs_only": args.subs_only,
            "listed_urls": listed_count,
            "unique_urls": unique_count,
            "ok_or_skipped": ok_or_skipped,
            "failed": failed,
            "archive_entries_before": before_archive_count,
            "archive_entries_after": after_archive_count,
            "new_archive_entries": new_archive_entries,
            "pending_checkpoint_file": str(pending_file),
            "stopped_due_to_auth_error": auth_error_found,
            "auth_error_url": auth_error_url,
            "auth_error_message": auth_error_message,
            "sample_failures": failures[:10],
        }

        totals["files"] += 1
        totals["listed_urls"] += listed_count
        totals["unique_urls"] += unique_count
        totals["ok_or_skipped"] += ok_or_skipped
        totals["failed"] += failed
        totals["new_archive_entries"] += new_archive_entries

        if auth_error_found:
            stopped_due_to_auth_error = True
            auth_stop_category = category
            auth_stop_url = auth_error_url
            auth_stop_message = auth_error_message
            print(
                "\nRun stopped due to cookie/auth error. Refresh cookies and rerun — "
                "this script will resume from the pending checkpoint."
            )
            break

    stats_payload = {
        "created_at_utc": created_at.isoformat(),
        "lists_dir": str(lists_dir),
        "output_dir": str(output_dir),
        "run_status": {
            "stopped_due_to_auth_error": stopped_due_to_auth_error,
            "auth_error_category": auth_stop_category,
            "auth_error_url": auth_stop_url,
            "auth_error_message": auth_stop_message,
            "resume_hint": "Refresh cookies and rerun with the same command",
        },
        "totals": totals,
        "files": all_stats,
    }

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2)

    print("\n" + "=" * 72)
    print("Per-procedure statistics")
    for cat in sorted(all_stats):
        s = all_stats[cat]
        print(
            f"  {cat}: listed={s['listed_urls']}, ok_or_skipped={s['ok_or_skipped']}, "
            f"failed={s['failed']}, new_entries={s['new_archive_entries']}"
        )
    print("-" * 72)
    print(
        f"TOTAL: files={totals['files']}, listed={totals['listed_urls']}, "
        f"ok_or_skipped={totals['ok_or_skipped']}, failed={totals['failed']}, "
        f"new_archive_entries={totals['new_archive_entries']}"
    )
    if stopped_due_to_auth_error:
        pending_path = all_stats[auth_stop_category]["pending_checkpoint_file"]
        print(
            f"\nSTOPPED: auth/cookie expiration — category={auth_stop_category}, "
            f"url={auth_stop_url}"
        )
        print(f"Pending checkpoint: {pending_path}")
        print("After refreshing cookies, rerun the same command to resume.")
    print(f"Stats JSON: {stats_path}")


if __name__ == "__main__":
    main()
