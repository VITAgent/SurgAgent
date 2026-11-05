"""Data integrity and path-boundary regressions for the new repository infrastructure."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "tools/data_registry.py"
spec = importlib.util.spec_from_file_location("data_registry", path)
registry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registry)


def test_same_size_corruption_is_detected(tmp_path):
    original = b'{"id":1}\n'
    target = tmp_path / "tasks.jsonl"
    target.write_bytes(original)
    item = {"path": target.name, "bytes": len(original), "sha256": hashlib.sha256(original).hexdigest()}
    assert registry.verify_file(tmp_path, item) is None
    target.write_bytes(b'{"id":2}\n')
    assert registry.verify_file(tmp_path, item) == "checksum mismatch"


@pytest.mark.parametrize("relative", ["../secret", "/absolute", "a/../../secret", "a\\..\\secret"])
def test_manifest_cannot_escape_root(tmp_path, relative):
    with pytest.raises(ValueError):
        registry.safe_path(tmp_path, relative)


def test_symlink_cannot_escape_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (tmp_path / "outside").write_text("outside")
    (root / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        registry.safe_path(root, "link")


def test_duplicate_manifest_paths_are_rejected(tmp_path):
    item = {"dataset": "hard", "path": "tasks.jsonl", "bytes": 0, "records": 0, "sha256": "0" * 64}
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text((json.dumps(item) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        registry.read_manifest(manifest, "hard")
