#!/usr/bin/env python3
"""List registered data or verify local task files against their versioned manifest."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def safe_path(root, relative):
    rel = PurePosixPath(relative)
    if not relative or rel.is_absolute() or ".." in rel.parts or "\\" in relative:
        raise ValueError(f"Unsafe manifest path: {relative}")
    path = (root / str(rel)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes source root: {relative}")
    return path


def read_manifest(path, dataset):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        safe_path(Path("/manifest-root"), row["path"])
        if row["dataset"] != dataset or row["path"] in seen:
            raise ValueError("Wrong dataset or duplicate manifest path")
        seen.add(row["path"])
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Invalid SHA-256")
        if any(type(row[key]) is not int or row[key] < 0 for key in ("bytes", "records")):
            raise ValueError("Invalid manifest counts")
    if not rows:
        raise ValueError("Empty data manifest")
    return rows


def verify_file(root, item):
    path = safe_path(root, item["path"])
    if not path.is_file():
        return "missing"
    if path.stat().st_size != item["bytes"]:
        return "size mismatch"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return None if digest.hexdigest() == item["sha256"] else "checksum mismatch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["list", "verify"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--dataset")
    args = parser.parse_args()
    catalog = json.loads((ROOT / "data/catalog.json").read_text())
    datasets = [d for d in catalog["datasets"] if args.dataset in (None, d["id"])]
    if not datasets:
        parser.error("Unknown dataset id")
    errors = []
    for dataset in datasets:
        manifest = safe_path(ROOT, dataset["manifest"])
        rows = read_manifest(manifest, dataset["id"])
        print(f"{dataset['id']}: {len(rows)} files, {sum(r['records'] for r in rows)} records; {dataset['status']}")
        if args.command == "verify":
            if args.root is None:
                parser.error("verify requires --root pointing to the local camera_ready copy")
            for row in rows:
                problem = verify_file(args.root, row)
                if problem:
                    errors.append(f"{row['path']}: {problem}")
    if errors:
        sys.exit("\n".join(errors))
    if args.command == "verify":
        print("All selected task files match the registered snapshot.")


if __name__ == "__main__":
    main()
