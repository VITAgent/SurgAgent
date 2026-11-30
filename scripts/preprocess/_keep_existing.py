"""Write label/template files without overwriting the tracked paper versions.

The repository tracks ``data/<dataset>/{labels,templates}/*.txt`` exactly as they
were used for the paper runs. The preprocessing scripts also carry built-in
copies (written when building into an empty output root). When a file already
exists it is kept, so re-running preprocessing into ``data/`` never changes the
benchmark prompts.
"""
from __future__ import annotations

from pathlib import Path


def write_unless_exists(path: Path | str, text: str) -> None:
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            print(f"  kept existing {path} (built-in text differs; the existing file is used)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
