"""Unified entry to run dataset preprocess scripts and a ``pilot`` split folder.

For ``split=pilot``, each dataset first runs the usual preprocess into a **source**
split (e.g. CholecT50 ``val``, HeiChole ``train``), then copies all
``*.jsonl`` into ``{output_root}/<dataset>/pilot/`` so ``pilot`` is a first-class
split alongside ``train`` / ``val`` / ``test``.

By default each ``pilot/<task>.jsonl`` keeps the first **20** lines only (per task);
pass ``pilot_max_per_task=0`` for a full copy.

``split=pilot`` runs preprocess in a **temporary** directory, then copies only
``labels/``, ``templates/``, and capped ``pilot/*.jsonl`` into *output_root* — it
does **not** leave ``train/`` / ``val/`` / ``test`` under that dataset folder
(stale dirs are removed). Use ``split=train`` (etc.) to materialize those splits.

CholecT50 additionally merges ``pilot/*.jsonl`` into ``{repo}/tasks/pilot.jsonl``
for backward compatibility with the Issue #2-style single file.

Every dataset's :meth:`TaskBuilder.build` summary includes ``splits_written`` (list of
split names materialized under ``output_root`` for that run, e.g. ``["pilot"]`` or
``["train"]``) so callers can rely on one field across CholecT50, HeiChole, Cholec80-CVS,
and Cataract101.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Canonical keys used for dispatch
CHOLECT50 = "cholect50"
HEICHOLE = "heichole"
CHOLEC80_CVS = "cholec80-cvs"
CATARACT101 = "cataract101"

# Dataset folder names under output_root (must match preprocess scripts)
_DATASET_DIR: dict[str, str] = {
    CHOLECT50: "cholect50",
    HEICHOLE: "heichole",
    CHOLEC80_CVS: "cholec80-CVS",
    CATARACT101: "cataract-101",
}

# Which existing split to copy into pilot/ (materialized JSONL tasks)
_PILOT_SOURCE_SPLIT: dict[str, str] = {
    CHOLECT50: "val",
    HEICHOLE: "train",
    CHOLEC80_CVS: "test",
    CATARACT101: "train",
}

# Keep in sync with scripts/preprocess/cholect50_to_jsonl.py TASKS
CHOLECT50_DEFAULT_TASKS: tuple[str, ...] = (
    "tool_detection",
    "phase_recognition",
    "triplet_detection",
    "tool_localization",
)

_DATASET_ALIASES: dict[str, str] = {
    CHOLECT50: CHOLECT50,
    "cholect50": CHOLECT50,
    "cholect50-challenge": CHOLECT50,
    "cholect50_challenge": CHOLECT50,
    "CholecT50": CHOLECT50,
    "Cholec50": CHOLECT50,
    HEICHOLE: HEICHOLE,
    "HeiChole": HEICHOLE,
    "Hei-Chole": HEICHOLE,
    CHOLEC80_CVS: CHOLEC80_CVS,
    "cholec80-CVS": CHOLEC80_CVS,
    "Cholec80CVS": CHOLEC80_CVS,
    CATARACT101: CATARACT101,
    "cataract-101": CATARACT101,
    "Cataract101": CATARACT101,
    "Cataract-101": CATARACT101,
}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def normalize_dataset(name: str) -> str:
    key = name.strip()
    if key in _DATASET_ALIASES:
        return _DATASET_ALIASES[key]
    lower = key.lower()
    if lower in _DATASET_ALIASES:
        return _DATASET_ALIASES[lower]
    raise ValueError(
        f"Unknown dataset {name!r}. Choose one of: "
        f"{sorted(set(_DATASET_ALIASES.values()))}"
    )


def _run_preprocess_script(script: str, argv: list[str]) -> None:
    root = repo_root()
    path = root / "scripts" / "preprocess" / script
    if not path.is_file():
        raise FileNotFoundError(f"Preprocess script not found: {path}")
    cmd = [sys.executable, str(path), *argv]
    subprocess.run(cmd, check=True, cwd=str(root))


def sync_subdirs(src_parent: Path, dst_parent: Path, names: tuple[str, ...]) -> None:
    """Copy each existing ``src_parent/<name>/`` to ``dst_parent/<name>/`` (replace)."""
    for name in names:
        src = src_parent / name
        if not src.is_dir():
            continue
        dst = dst_parent / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def strip_standard_splits(dataset_dir: Path) -> None:
    """Remove ``train`` / ``val`` / ``test`` under *dataset_dir* if present."""
    for s in ("train", "val", "test"):
        p = dataset_dir / s
        if p.is_dir():
            shutil.rmtree(p)


def copy_split_jsonls_to_pilot_folder(
    output_root: Path,
    dataset_dirname: str,
    from_split: str,
    *,
    max_lines_per_file: int | None = None,
    source_split_dir: Path | None = None,
) -> tuple[Path, list[str]]:
    """Copy ``*.jsonl`` from source split into ``.../pilot/``.

    If *source_split_dir* is set, read JSONLs from that directory instead of
    ``{output_root}/{dataset_dirname}/{from_split}/``.

    If *max_lines_per_file* is a positive int, each output file keeps at most that
    many JSON objects (first valid lines in file order). If ``None``, copy whole
    files (same as ``shutil.copy2``).

    Existing ``pilot/*.jsonl`` files are removed first.
    """
    root = Path(output_root).resolve()
    src = (
        Path(source_split_dir).resolve()
        if source_split_dir is not None
        else root / dataset_dirname / from_split
    )
    dst = root / dataset_dirname / "pilot"
    if not src.is_dir():
        raise FileNotFoundError(f"Pilot source split missing: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    for p in dst.glob("*.jsonl"):
        p.unlink()
    copied: list[str] = []
    for fp in sorted(src.glob("*.jsonl")):
        target = dst / fp.name
        if max_lines_per_file is None or max_lines_per_file <= 0:
            shutil.copy2(fp, target)
        else:
            kept: list[str] = []
            with fp.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    json.loads(line)
                    kept.append(line)
                    if len(kept) >= max_lines_per_file:
                        break
            target.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        copied.append(fp.name)
    if not copied:
        raise FileNotFoundError(f"No *.jsonl under {src}")
    return dst, copied


def merge_pilot_folder_to_jsonl(
    pilot_dir: Path,
    pilot_out: Path | None = None,
) -> tuple[Path, int]:
    """Concatenate ``pilot_dir/*.jsonl`` (sorted by name) into one JSONL file."""
    pilot_dir = Path(pilot_dir).resolve()
    files = sorted(pilot_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No *.jsonl under {pilot_dir}")

    out = pilot_out if pilot_out is not None else repo_root() / "tasks" / "pilot.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out.open("w", encoding="utf-8") as dest:
        for fp in files:
            for line in fp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                json.loads(line)
                dest.write(line + "\n")
                n += 1
    return out, n


def merge_cholect50_val_to_pilot_jsonl(
    output_root: Path,
    pilot_out: Path | None = None,
) -> tuple[Path, int]:
    """Backward compat: merge from ``cholect50/pilot/`` if present, else ``val/``."""
    root = Path(output_root).resolve()
    pilot_sub = root / "cholect50" / "pilot"
    if pilot_sub.is_dir() and any(pilot_sub.glob("*.jsonl")):
        return merge_pilot_folder_to_jsonl(pilot_sub, pilot_out)
    val_dir = root / "cholect50" / "val"
    return merge_pilot_folder_to_jsonl(val_dir, pilot_out)


class TaskBuilder:
    """Thin wrapper around checked-in preprocess CLIs."""

    def __init__(self, output_root: Path | str) -> None:
        self.output_root = Path(output_root).resolve()

    def _finalize_pilot_split(
        self,
        ds: str,
        summary: dict[str, Any],
        *,
        pilot_max_per_task: int = 20,
        source_split_dir: Path | None = None,
    ) -> None:
        """Copy source split JSONLs into ``data/<ds>/pilot/``; CholecT50 → ``tasks/pilot.jsonl``."""
        dirname = _DATASET_DIR[ds]
        from_split = _PILOT_SOURCE_SPLIT[ds]
        cap = None if pilot_max_per_task <= 0 else pilot_max_per_task
        pilot_dir, files = copy_split_jsonls_to_pilot_folder(
            self.output_root,
            dirname,
            from_split,
            max_lines_per_file=cap,
            source_split_dir=source_split_dir,
        )
        summary["pilot_dir"] = str(pilot_dir)
        summary["pilot_source_split"] = from_split
        summary["pilot_tasks"] = files
        summary["pilot_max_per_task"] = cap if cap is not None else "full"
        extra_out = summary.pop("_pilot_out", None)
        if ds == CHOLECT50:
            pout = Path(extra_out).resolve() if extra_out else None
            path, n = merge_pilot_folder_to_jsonl(pilot_dir, pout)
            summary["pilot_jsonl"] = str(path)
            summary["pilot_lines"] = n

    def build(
        self,
        dataset: str,
        *,
        split: str = "pilot",
        cholect50_source: Path | str | None = None,
        cholect50_tasks: list[str] | None = None,
        cholect50_media_mode: str = "image",
        cholect50_max_tasks: int | None = None,
        heichole_source_dir: Path | str | None = None,
        heichole_require_frames: bool = False,
        cholec80cvs_xlsx: Path | str | None = None,
        cholec80cvs_frames_root: Path | str | None = None,
        cataract101_videos_csv: Path | str | None = None,
        cataract101_annotations_csv: Path | str | None = None,
        pilot_out: Path | str | None = None,
        pilot_max_per_task: int = 20,
    ) -> dict[str, Any]:
        """Run preprocess for *dataset*.

        ``split=pilot`` materializes ``{output_root}/<dataset>/pilot/*.jsonl`` from a
        dataset-specific source split (see module ``_PILOT_SOURCE_SPLIT``).
        Each task file keeps at most *pilot_max_per_task* lines (default 20); use
        ``0`` for a full copy of every task JSONL.
        CholecT50 also writes ``tasks/pilot.jsonl``.

        The returned summary always includes ``splits_written`` (and pilot runs add
        ``pilot_staged``, ``pilot_dir``, etc. via :meth:`_finalize_pilot_split`).
        """
        ds = normalize_dataset(dataset)
        summary: dict[str, Any] = {"dataset": ds, "output_root": str(self.output_root)}
        if pilot_out is not None:
            summary["_pilot_out"] = str(Path(pilot_out).resolve())

        if ds == CHOLECT50:
            if cholect50_source is None:
                raise ValueError("CholecT50 requires cholect50_source= path to raw data root")
            src = Path(cholect50_source).resolve()

            tasks = cholect50_tasks
            if tasks is None:
                tasks = list(CHOLECT50_DEFAULT_TASKS)

            if split == "pilot":
                splits = ["val"]
            elif split == "all":
                splits = ["train", "val", "test"]
            else:
                splits = [split]

            argv_tail: list[str] = [
                "--source",
                str(src),
                "--splits",
                *splits,
                "--tasks",
                *tasks,
                "--media-mode",
                cholect50_media_mode,
            ]
            if cholect50_max_tasks is not None:
                argv_tail.extend(["--max-tasks", str(cholect50_max_tasks)])

            if split == "pilot":
                with tempfile.TemporaryDirectory() as td:
                    troot = Path(td)
                    argv = [
                        *argv_tail[:2],
                        "--output-root",
                        str(troot),
                        *argv_tail[2:],
                    ]
                    _run_preprocess_script("preprocess_cholect50.py", argv)
                    final_ds = self.output_root / "cholect50"
                    final_ds.mkdir(parents=True, exist_ok=True)
                    tmp_ds = troot / "cholect50"
                    sync_subdirs(tmp_ds, final_ds, ("labels", "templates"))
                    strip_standard_splits(final_ds)
                    summary["splits_written"] = ["pilot"]
                    summary["pilot_staged"] = True
                    self._finalize_pilot_split(
                        ds,
                        summary,
                        pilot_max_per_task=pilot_max_per_task,
                        source_split_dir=tmp_ds / "val",
                    )
            else:
                argv = [
                    *argv_tail[:2],
                    "--output-root",
                    str(self.output_root),
                    *argv_tail[2:],
                ]
                _run_preprocess_script("preprocess_cholect50.py", argv)
                summary["splits_written"] = splits

            return summary

        if ds == HEICHOLE:
            sd = Path(heichole_source_dir or "heichole").resolve()
            eff = "train" if split == "pilot" else split
            argv_common = [
                "--source-dir",
                str(sd),
                "--split",
                eff,
            ]
            if heichole_require_frames:
                argv_common.append("--require-frames")

            if split == "pilot":
                with tempfile.TemporaryDirectory() as td:
                    troot = Path(td)
                    argv = [
                        *argv_common[:2],
                        "--output-root",
                        str(troot),
                        *argv_common[2:],
                    ]
                    _run_preprocess_script("preprocess_heichole.py", argv)
                    final_ds = self.output_root / "heichole"
                    final_ds.mkdir(parents=True, exist_ok=True)
                    tmp_ds = troot / "heichole"
                    sync_subdirs(tmp_ds, final_ds, ("labels", "templates"))
                    strip_standard_splits(final_ds)
                    summary["splits_written"] = ["pilot"]
                    summary["pilot_staged"] = True
                    self._finalize_pilot_split(
                        ds,
                        summary,
                        pilot_max_per_task=pilot_max_per_task,
                        source_split_dir=tmp_ds / "train",
                    )
            else:
                argv = [
                    *argv_common[:2],
                    "--output-root",
                    str(self.output_root),
                    *argv_common[2:],
                ]
                _run_preprocess_script("preprocess_heichole.py", argv)
                summary["splits_written"] = [eff]
            return summary

        if ds == CHOLEC80_CVS:
            if cholec80cvs_xlsx is None:
                raise ValueError("Cholec80-CVS requires cholec80cvs_xlsx=")
            argv_mid = [
                "--xlsx",
                str(Path(cholec80cvs_xlsx).resolve()),
            ]
            if cholec80cvs_frames_root is not None:
                argv_mid.extend(
                    ["--frames-root", str(Path(cholec80cvs_frames_root).resolve())]
                )

            if split == "pilot":
                with tempfile.TemporaryDirectory() as td:
                    troot = Path(td)
                    argv = [
                        *argv_mid,
                        "--output-root",
                        str(troot),
                    ]
                    _run_preprocess_script("preprocess_cholec80cvs.py", argv)
                    final_ds = self.output_root / "cholec80-CVS"
                    final_ds.mkdir(parents=True, exist_ok=True)
                    tmp_ds = troot / "cholec80-CVS"
                    sync_subdirs(tmp_ds, final_ds, ("labels", "templates"))
                    strip_standard_splits(final_ds)
                    summary["splits_written"] = ["pilot"]
                    summary["pilot_staged"] = True
                    self._finalize_pilot_split(
                        ds,
                        summary,
                        pilot_max_per_task=pilot_max_per_task,
                        source_split_dir=tmp_ds / "test",
                    )
            else:
                if split not in {"train", "test", "all", None}:
                    raise ValueError(
                        f"Unsupported split for cholec80-cvs (non-pilot): {split!r}. "
                        "Supported: 'train', 'test', 'all'."
                    )
                final_ds = self.output_root / "cholec80-CVS"
                argv = [
                    *argv_mid,
                    "--output-root",
                    str(self.output_root),
                ]
                _run_preprocess_script("preprocess_cholec80cvs.py", argv)
                if split == "train":
                    test_dir = final_ds / "test"
                    if test_dir.exists():
                        shutil.rmtree(test_dir)
                    summary["splits_written"] = ["train"]
                elif split == "test":
                    train_dir = final_ds / "train"
                    if train_dir.exists():
                        shutil.rmtree(train_dir)
                    summary["splits_written"] = ["test"]
                else:
                    summary["splits_written"] = ["train", "test"]
            return summary

        if ds == CATARACT101:
            if cataract101_videos_csv is None or cataract101_annotations_csv is None:
                raise ValueError(
                    "Cataract101 requires cataract101_videos_csv= and cataract101_annotations_csv="
                )
            argv_mid = [
                "--videos-csv",
                str(Path(cataract101_videos_csv).resolve()),
                "--annotations-csv",
                str(Path(cataract101_annotations_csv).resolve()),
            ]

            if split == "pilot":
                with tempfile.TemporaryDirectory() as td:
                    troot = Path(td)
                    argv = [
                        *argv_mid,
                        "--output-root",
                        str(troot),
                    ]
                    _run_preprocess_script("preprocess_cataract101.py", argv)
                    final_ds = self.output_root / "cataract-101"
                    final_ds.mkdir(parents=True, exist_ok=True)
                    tmp_ds = troot / "cataract-101"
                    sync_subdirs(tmp_ds, final_ds, ("labels", "templates"))
                    strip_standard_splits(final_ds)
                    summary["splits_written"] = ["pilot"]
                    summary["pilot_staged"] = True
                    self._finalize_pilot_split(
                        ds,
                        summary,
                        pilot_max_per_task=pilot_max_per_task,
                        source_split_dir=tmp_ds / "train",
                    )
            else:
                if split not in {"train", "all", None}:
                    raise ValueError(
                        f"Unsupported split for cataract101 (non-pilot): {split!r}. "
                        "Supported: 'train', 'all'."
                    )
                argv = [
                    *argv_mid,
                    "--output-root",
                    str(self.output_root),
                ]
                _run_preprocess_script("preprocess_cataract101.py", argv)
                summary["splits_written"] = ["train"]
            return summary

        raise AssertionError(f"Unhandled dataset {ds}")
