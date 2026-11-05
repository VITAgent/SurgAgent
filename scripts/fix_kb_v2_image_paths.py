"""Patch issue-81 records' image_path so it resolves on Alex.

The May-3 jina_v4 zip baked Abdullah's Mac SSD path into payload.image_path:

    /Volumes/Samsung SSD-Bachelorarbeit/Research_data/...

After issue81_caption_mentions migration (scripts/migrate_kb_v2_issue81.py),
6,480 issue-81 records in the live qdrant_server still carry that path, so
retrieval returns image_path strings the agent cannot open.

The May-4 ``..._with_assets_relative_...`` zip ships the same 37,672 points
(byte-identical vectors, byte-identical payload except image_path) plus the
Research_data asset tree. Step 1 of the fix extracts that tree to
``surgagent/knowledge_base/data/derived/kb_v2/assets/Research_data``. This
script does the rest: rewrite image_path on the live server and on disk to
absolute paths under that root. Vectors and other payload fields are not
touched.

Workflow:

    # 1) start qdrant SBATCH (run_qdrant_server.sh) and wait for url.txt
    # 2) dry-run
    PY=/home/atuin/b306dd/b306dd11/software/private/conda/envs/surgbench/bin/python
    PYTHONPATH=/home/atuin/b306dd/b306dd11/pysite_kb/lib/python3.10/site-packages \
      $PY scripts/fix_kb_v2_image_paths.py
    # 3) apply
    PYTHONPATH=... $PY scripts/fix_kb_v2_image_paths.py --apply
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path("/anvme/workspace/b306dd11-surggym/SurgAgentGym")
COLLECTION = "surgagent_kb_v2"

OLD_PREFIX = "/Volumes/Samsung SSD-Bachelorarbeit/Research_data/"
ASSETS_ROOT = REPO_ROOT / "surgagent/knowledge_base/data/derived/kb_v2/assets"
NEW_PREFIX = str(ASSETS_ROOT / "Research_data") + "/"

URL_FILE = REPO_ROOT / "logs/qdrant_server/url.txt"
ITEMS_JSONL = (
    REPO_ROOT
    / "surgagent/knowledge_base/data/derived/kb_v2/output/_merged/items.jsonl"
)
NEW_ZIP_QDRANT = REPO_ROOT / "_tmp_kb_check_does_not_exist"  # set via --new-zip-qdrant


def read_qdrant_url() -> str:
    if not URL_FILE.exists():
        sys.exit(f"[fatal] {URL_FILE} not found - submit run_qdrant_server.sh first")
    return URL_FILE.read_text().strip()


def collect_live_payloads(client) -> dict[str | int, str]:
    """Return {point_id: image_path} for every live point with non-null image_path."""
    out: dict[str | int, str] = {}
    offset = None
    total = 0
    while True:
        pts, offset = client.scroll(
            collection_name=COLLECTION,
            limit=2048,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )
        for p in pts:
            total += 1
            ip = (p.payload or {}).get("image_path")
            if ip:
                out[p.id] = ip
        if offset is None:
            break
    print(f"[live] scanned {total} points, {len(out)} have image_path")
    return out


def collect_zip_payloads(zip_qdrant_dir: Path) -> dict[str | int, str]:
    """Return {point_id: image_path} from the new zip's embedded qdrant."""
    from qdrant_client import QdrantClient

    src = QdrantClient(path=str(zip_qdrant_dir))
    out: dict[str | int, str] = {}
    offset = None
    while True:
        pts, offset = src.scroll(
            collection_name=COLLECTION,
            limit=2048,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )
        for p in pts:
            ip = (p.payload or {}).get("image_path")
            if ip:
                out[p.id] = ip
        if offset is None:
            break
    src.close()
    print(f"[zip] {len(out)} image-bearing points")
    return out


def derive_new_path(old_path: str) -> str | None:
    """Map OLD_PREFIX absolute Mac path -> NEW_PREFIX absolute Alex path.

    Returns None if old_path does not start with OLD_PREFIX (caller should
    leave that record alone).
    """
    if not old_path.startswith(OLD_PREFIX):
        return None
    return NEW_PREFIX + old_path[len(OLD_PREFIX):]


def cross_check(live: dict, zip_paths: dict, max_report: int = 5) -> tuple[int, list[str]]:
    """Confirm prefix-swap on each live record matches the new zip's relative path.

    Mismatches are returned as printable lines (no exception thrown so the
    caller can decide whether to abort).
    """
    common = set(live.keys()) & set(zip_paths.keys())
    mismatches: list[str] = []
    for pid in common:
        derived = derive_new_path(live[pid])
        if derived is None:
            continue
        # Strip absolute root, compare to zip relative
        derived_rel = derived[len(str(ASSETS_ROOT)) + 1 :]  # "Research_data/..."
        if derived_rel != zip_paths[pid]:
            if len(mismatches) < max_report:
                mismatches.append(
                    f"id={pid}\n    live: {live[pid]}\n    derived_rel: {derived_rel}\n    zip_rel: {zip_paths[pid]}"
                )
    return len(common), mismatches


def patch_qdrant(client, live: dict, dry_run: bool) -> tuple[int, int, int]:
    swapped = 0
    skipped_already = 0
    skipped_other = 0
    sample_shown = 0
    started = time.time()
    next_log = 1000

    for pid, old_path in live.items():
        new_path = derive_new_path(old_path)
        if new_path is None:
            if old_path.startswith(str(ASSETS_ROOT)):
                skipped_already += 1  # already patched
            else:
                skipped_other += 1  # e.g., back-fill anvme path - leave alone
            continue
        if sample_shown < 3:
            print(f"  sample[{sample_shown}] id={pid}\n    old: {old_path}\n    new: {new_path}")
            sample_shown += 1
        if not dry_run:
            client.set_payload(
                collection_name=COLLECTION,
                points=[pid],
                payload={"image_path": new_path},
            )
        swapped += 1
        if swapped >= next_log:
            elapsed = time.time() - started
            print(f"[qdrant] {'(dry) ' if dry_run else ''}{swapped} swapped ({elapsed:.0f}s)")
            next_log += 1000

    return swapped, skipped_already, skipped_other


def patch_items_jsonl(dry_run: bool) -> tuple[int, int]:
    if not ITEMS_JSONL.exists():
        print(f"[items.jsonl] {ITEMS_JSONL} missing, skipping disk patch")
        return 0, 0
    swapped = 0
    untouched = 0
    tmp_path = ITEMS_JSONL.with_suffix(".jsonl.tmp")
    with ITEMS_JSONL.open("r", encoding="utf-8") as inp, (
        tmp_path.open("w", encoding="utf-8") if not dry_run else open("/dev/null", "w")
    ) as out:
        for line in inp:
            d = json.loads(line)
            ip = d.get("image_path")
            if isinstance(ip, str) and ip.startswith(OLD_PREFIX):
                d["image_path"] = NEW_PREFIX + ip[len(OLD_PREFIX):]
                swapped += 1
                out.write(json.dumps(d, ensure_ascii=False) + "\n")
            else:
                untouched += 1
                out.write(line if line.endswith("\n") else line + "\n")
    if not dry_run:
        tmp_path.replace(ITEMS_JSONL)
        print(f"[items.jsonl] wrote {ITEMS_JSONL} ({swapped} swapped, {untouched} untouched)")
    else:
        print(f"[items.jsonl] (dry) would swap {swapped}, leave {untouched}")
    return swapped, untouched


def verify_files_on_disk(live: dict, max_report: int = 5) -> tuple[int, int, list[str]]:
    """After patching, confirm new absolute paths exist on disk."""
    ok = 0
    missing = 0
    samples: list[str] = []
    for pid, old_path in live.items():
        new_path = derive_new_path(old_path)
        if new_path is None:
            continue
        if Path(new_path).is_file():
            ok += 1
        else:
            missing += 1
            if len(samples) < max_report:
                samples.append(f"id={pid}  {new_path}")
    return ok, missing, samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="actually write changes (default: dry run)")
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--new-zip-qdrant", default=None,
                        help="path to the May-4 zip's index/qdrant for cross-check (optional)")
    parser.add_argument("--skip-qdrant", action="store_true")
    parser.add_argument("--skip-items", action="store_true")
    parser.add_argument("--skip-cross-check", action="store_true")
    parser.add_argument("--skip-verify-files", action="store_true")
    args = parser.parse_args()

    dry_run = not args.apply
    print(f"[fix] mode = {'APPLY' if args.apply else 'DRY-RUN'}")
    print(f"[fix] OLD_PREFIX = {OLD_PREFIX}")
    print(f"[fix] NEW_PREFIX = {NEW_PREFIX}")

    live: dict = {}
    if not args.skip_qdrant:
        from qdrant_client import QdrantClient

        url = args.qdrant_url or read_qdrant_url()
        print(f"[fix] qdrant url = {url}")
        client = QdrantClient(url=url, timeout=120)
        live = collect_live_payloads(client)

        if not args.skip_cross_check and args.new_zip_qdrant:
            zip_paths = collect_zip_payloads(Path(args.new_zip_qdrant))
            ncommon, mismatches = cross_check(live, zip_paths)
            print(f"[cross-check] common ids = {ncommon}, mismatches = {len(mismatches)}")
            if mismatches:
                print("[cross-check] first mismatches:")
                for m in mismatches:
                    print("  " + m)
                if args.apply:
                    sys.exit("[fatal] cross-check failed, aborting --apply")

        sw, sa, so = patch_qdrant(client, live, dry_run=dry_run)
        print(f"[qdrant] swapped={sw} already_patched={sa} other_root_left_alone={so}")
        client.close()

    if not args.skip_items:
        patch_items_jsonl(dry_run=dry_run)

    if not args.skip_verify_files and live:
        ok, missing, samples = verify_files_on_disk(live)
        print(f"[verify] file_exists ok={ok}  missing={missing}")
        if samples:
            print("[verify] missing samples:")
            for s in samples:
                print("  " + s)


if __name__ == "__main__":
    main()
