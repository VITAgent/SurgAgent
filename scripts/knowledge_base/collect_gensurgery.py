import argparse
import importlib.util
import json
import re
import shutil
import time
from collections.abc import Iterable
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


def resolve_path(path_str: str, script_dir: Path) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return script_dir / path


def with_timestamp_suffix(path: Path, stamp: str) -> Path:
    return path.with_name(f"{path.stem}_{stamp}{path.suffix}")


def load_urls(txt_path: Path) -> list[str]:
    urls: list[str] = []
    with txt_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            urls.append(line)
    return urls


def unique_in_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def write_urls(path: Path, urls: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for url in urls:
            handle.write(f"{url}\n")


def is_auth_error_message(message: str) -> bool:
    text = message.lower()
    return any(pattern in text for pattern in AUTH_ERROR_PATTERNS)


def is_rate_limit_message(message: str) -> bool:
    text = message.lower()
    return any(pattern in text for pattern in RATE_LIMIT_PATTERNS)


class YTDLPLogger:
    """Forward yt-dlp logs to stdout while retaining the latest error."""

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
    browser = browser.lower()
    keyring = keyring.upper() if keyring else None
    return (browser, profile, keyring, container)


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
                    f"WARNING: requested JS runtime '{runtime}' was not found in PATH. "
                    "Install it or provide an explicit path: --js-runtime runtime:/abs/path/to/bin"
                )
                continue
            config["path"] = runtime_path
        runtimes[runtime] = config
    return runtimes


def autodetect_js_runtimes() -> dict[str, dict[str, str]]:
    runtimes: dict[str, dict[str, str]] = {}
    for runtime in JS_RUNTIME_ORDER:
        runtime_binary = "qjs" if runtime == "quickjs" else runtime
        runtime_path = shutil.which(runtime_binary)
        if runtime_path:
            runtimes[runtime] = {"path": runtime_path}
    return runtimes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download YouTube links from every .txt file in a directory. "
            "Each .txt file is saved to its own output subfolder named after the file stem."
        )
    )
    parser.add_argument(
        "--lists-dir",
        default="../../raw_data/knowledge_base/gensurgery/videos_to_download",
        help="Folder containing URL txt files",
    )
    parser.add_argument(
        "--output-dir",
        default="../../raw_data/knowledge_base/gensurgery/videos",
        help="Folder where videos will be saved",
    )
    parser.add_argument(
        "--stats-file",
        default="../../raw_data/knowledge_base/gensurgery/download_stats.json",
        help="Where to write JSON statistics",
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
        help=(
            "Download English subtitles/captions when available, including "
            "creator-provided and YouTube auto-generated tracks (default: enabled)"
        ),
    )
    parser.add_argument(
        "--subs-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Download subtitles/captions only and skip video media downloads. "
            "Uses a separate subtitle archive so captions can be fetched even when "
            "the video archive already marks the URL as downloaded."
        ),
    )
    parser.add_argument(
        "--remote-component",
        action="append",
        default=None,
        help=(
            "Allow yt-dlp remote components (repeatable). "
            "Example: --remote-component ejs:github"
        ),
    )
    parser.add_argument(
        "--resume-pending",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Resume from per-category pending URL checkpoint files if present "
            "(default: enabled)"
        ),
    )
    parser.add_argument(
        "--stop-on-auth-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Stop current run as soon as an auth/cookie error is detected and save remaining URLs "
            "to a pending checkpoint file (default: enabled)"
        ),
    )
    parser.add_argument(
        "--rate-limit-backoff",
        type=float,
        default=60.0,
        help="Seconds to sleep after a detected 429/Too Many Requests error (default: 60.0)",
    )
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=3,
        help="Number of retries for the same URL after a detected rate-limit error (default: 2)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    script_dir = Path(__file__).resolve().parent

    if args.subs_only and not args.write_subs:
        raise ValueError("--subs-only requires subtitle downloading; remove --no-write-subs")

    lists_dir = resolve_path(args.lists_dir, script_dir)
    output_dir = resolve_path(args.output_dir, script_dir)
    created_at = datetime.now(timezone.utc)
    created_at_iso = created_at.isoformat()
    stats_path = with_timestamp_suffix(
        resolve_path(args.stats_file, script_dir),
        created_at.strftime("%Y%m%d_%H%M%S"),
    )

    if not lists_dir.exists():
        raise FileNotFoundError(f"List directory does not exist: {lists_dir}")

    txt_files = sorted(path for path in lists_dir.glob("*.txt") if path.is_file())
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {lists_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    yt_dlp_ejs_installed = importlib.util.find_spec("yt_dlp_ejs") is not None

    if args.js_runtime:
        js_runtimes = parse_js_runtime_arg(args.js_runtime)
        if not js_runtimes:
            print(
                "WARNING: no requested JS runtime is available. "
                "YouTube downloads may fail with n-challenge errors."
            )
    else:
        js_runtimes = autodetect_js_runtimes()
        if not js_runtimes:
            print(
                "WARNING: no JS runtime detected (deno/node/quickjs/bun). "
                "To reduce YouTube extraction warnings, install one or pass --js-runtime."
            )

    remote_components = list(args.remote_component or [])
    if not remote_components and not yt_dlp_ejs_installed:
        remote_components = ["ejs:github"]
        print(
            "INFO: yt_dlp_ejs is not installed; enabling fallback remote component: ejs:github"
        )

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
    auth_stop_category = ""
    auth_stop_url = ""
    auth_stop_message = ""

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
        duplicates = listed_count - unique_count

        print(
            f"\n[{category}] listed={listed_count}, unique={unique_count}, "
            f"duplicates_removed={duplicates}, source={list_source.name}"
        )

        before_archive_count = count_nonempty_lines(archive_file)

        ydl_opts = {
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
        ok_or_skipped = 0
        failed = 0
        failures: list[dict[str, str]] = []
        auth_error_found = False
        auth_error_url = ""
        auth_error_message = ""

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
                                f"[{category}] Rate limit detected on attempt {attempts}. "
                                f"Sleeping {args.rate_limit_backoff:.1f}s, then retrying."
                            )
                            time.sleep(args.rate_limit_backoff)
                        break
                        failed += 1
                        failures.append({"url": url, "error": error_message})
                        break
                    except Exception as exc:  # noqa: BLE001
                        error_message = str(exc)
                        if is_rate_limit_message(error_message) and attempts <= args.rate_limit_retries:
                            print(
                                f"[{category}] Rate limit detected on attempt {attempts}. "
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
                                f"[{category}] AUTH ERROR detected. Saved {len(remaining_urls)} pending URLs to {pending_file}"
                            )
                        break
                if auth_error_found:
                    break

        after_archive_count = count_nonempty_lines(archive_file)
        new_archive_entries = max(0, after_archive_count - before_archive_count)

        if not auth_error_found and pending_file.exists():
            pending_file.unlink()

        file_stats = {
            "txt_file": str(txt_file),
            "list_source": str(list_source),
            "used_pending_checkpoint": used_pending_checkpoint,
            "output_dir": str(category_dir),
            "subs_only": args.subs_only,
            "listed_urls": listed_count,
            "unique_urls": unique_count,
            "duplicates_removed": duplicates,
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
        all_stats[category] = file_stats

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
                "\nRun stopped due to cookie/auth error. Refresh cookies and rerun the same command; "
                "this script will resume from the pending checkpoint."
            )
            break

    stats_payload = {
        "created_at_utc": created_at_iso,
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
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(stats_payload, handle, indent=2)

    print("\n" + "=" * 72)
    print("Per-file statistics")
    for category in sorted(all_stats):
        stat = all_stats[category]
        print(
            f"{category}: listed={stat['listed_urls']}, unique={stat['unique_urls']}, "
            f"ok_or_skipped={stat['ok_or_skipped']}, failed={stat['failed']}, "
            f"new_archive_entries={stat['new_archive_entries']}"
        )
    print("-" * 72)
    print(
        f"TOTAL: files={totals['files']}, listed={totals['listed_urls']}, "
        f"unique={totals['unique_urls']}, ok_or_skipped={totals['ok_or_skipped']}, "
        f"failed={totals['failed']}, new_archive_entries={totals['new_archive_entries']}"
    )
    if stopped_due_to_auth_error:
        pending_path = all_stats[auth_stop_category]["pending_checkpoint_file"]
        print(
            "STOPPED: auth/cookie expiration detected. "
            f"category={auth_stop_category}, url={auth_stop_url}"
        )
        print(f"Pending checkpoint saved at: {pending_path}")
        print("After refreshing cookies, rerun the same command to resume.")
    print(f"Stats JSON saved to: {stats_path}")


if __name__ == "__main__":
    main()


# python download_videos.py --cookies cookies.txt --js-runtime node
# python download_videos.py --cookies cookies.txt --js-runtime node --remote-component ejs:github

# python scripts/knowledge_base/collect_gensurgery.py --subs-only --cookies raw_data/knowledge_base/gensurgery/cookies.txt --js-runtime node