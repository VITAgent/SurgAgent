#!/usr/bin/env python3
"""Read-only JSONL inventory. Emit paths, sizes, counts and hashes, never QA content."""
import argparse
import hashlib
import json
from pathlib import Path


def index(root, directory, dataset):
    root = Path(root).resolve()
    directory = (root / directory).resolve()
    if not directory.is_relative_to(root) or not directory.is_dir():
        raise ValueError("Dataset directory must exist inside the source root")
    paths = sorted(directory.rglob("*.jsonl"))
    if not paths:
        raise ValueError("No JSONL files found")
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Refusing a symlink or path outside the source root")
        digest, records, size = hashlib.sha256(), 0, 0
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                size += len(line)
                if line.strip():
                    json.loads(line)  # fail on malformed JSON, without emitting its content
                    records += 1
        yield {"dataset": dataset, "path": path.relative_to(root).as_posix(),
               "bytes": size, "records": records, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    for item in index(args.root, args.directory, args.dataset):
        print(json.dumps(item, sort_keys=True))


if __name__ == "__main__":
    main()
