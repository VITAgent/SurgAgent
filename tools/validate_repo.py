#!/usr/bin/env python3
"""Check release metadata, manifests and tracked-file hygiene without models or data."""
import json
from pathlib import Path
import re
import subprocess
import sys

from data_registry import ROOT, read_manifest, safe_path


def main():
    errors = []
    catalog = json.loads((ROOT / "data/catalog.json").read_text())
    ids = set()
    for dataset in catalog["datasets"]:
        if dataset["id"] in ids:
            errors.append("Duplicate dataset id")
        ids.add(dataset["id"])
        rows = read_manifest(safe_path(ROOT, dataset["manifest"]), dataset["id"])
        if len(rows) != dataset["observed_files"] or sum(r["records"] for r in rows) != dataset["observed_records"]:
            errors.append(f"Manifest totals disagree with catalog: {dataset['id']}")
        if dataset["status"] == "public" and not dataset.get("license"):
            errors.append(f"Public dataset needs a documented license: {dataset['id']}")
    provenance = json.loads((ROOT / "docs/source_provenance.json").read_text())
    if not re.fullmatch(r"[0-9a-f]{40}", provenance["source_commit"]):
        errors.append("Source commit must be a full SHA")
    paths = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT).decode().split("\0")
    secret = re.compile(rb"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{32,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16})\b|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
    excluded = {".git", ".venv", "__pycache__", ".cache", "raw_data", "camera_ready", "node_modules"}
    for relative in filter(None, paths):
        path = ROOT / relative
        if not path.is_file():
            continue
        if path.is_symlink() or any(part in excluded for part in path.parts):
            errors.append(f"Unwanted tracked path: {relative}")
        if path.name.startswith(".env") and path.name != ".env.example":
            errors.append(f"Environment credentials must not be tracked: {relative}")
        if path.stat().st_size > 5 * 1024 * 1024:
            errors.append(f"Large tracked file: {relative}")
        if secret.search(path.read_bytes()):
            errors.append(f"Possible credential in {relative} (value not printed)")
    if errors:
        sys.exit("\n".join(errors))
    print(f"OK: {len(ids)} data versions; provenance and tracked-file checks passed.")


if __name__ == "__main__":
    main()
