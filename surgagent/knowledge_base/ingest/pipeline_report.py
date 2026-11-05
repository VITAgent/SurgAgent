"""KB ingest pipeline visualization (#82).

Passive reader over the six stage manifests (``stage1_classified/manifest.json``
through ``output/index/manifest.json``) plus opportunistic drill-down into
per-source chunk/embedding stats. Produces:

* **Tier 1** — a ``rich`` table printed to stdout at the end of an ingest run
  (or at any time -- nothing is mutated, we only read the manifests).
* **Tier 2** — a Markdown report (``reports/ingest_YYYYMMDD.md``) with a
  Mermaid flowchart and a per-stage stats table, committable for version
  history across runs.

The reader is intentionally tolerant: missing manifests are reported as
``None`` rather than raised, so the command works mid-pipeline (``stage3``
done, ``stage5`` not yet run) and gives the operator a status snapshot.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from surgagent.knowledge_base.ingest._paths import KB_V2_ROOT, kb_v2_stage_dir


@dataclass
class StageSnapshot:
    """Per-stage summary pulled from its ``manifest.json``."""

    name: str
    manifest_path: Path
    created_at: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    present: bool = False


@dataclass
class PipelineSnapshot:
    """Full pipeline snapshot across all stages."""

    stages: list[StageSnapshot]
    root: Path

    def by_name(self, name: str) -> StageSnapshot | None:
        for stage in self.stages:
            if stage.name == name:
                return stage
        return None


_STAGE_KEYS = ("stage1", "stage2", "stage3", "stage4", "stage5", "output")
_DISPLAY_NAMES = {
    "stage1": "Stage 1 — Classify",
    "stage2": "Stage 2 — Layout",
    "stage3": "Stage 3 — Handled elements",
    "stage4": "Stage 4 — Chunks",
    "stage5": "Stage 5 — Embeddings",
    "output": "Output — Qdrant index",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


def _summarize_stage(stage_key: str, manifest: dict[str, Any] | None) -> dict[str, Any]:
    """Extract the small set of numbers we want to display for this stage."""
    if manifest is None:
        return {}
    if stage_key == "stage1":
        return {
            "sources_total": manifest.get("num_sources"),
            "sources_ready": manifest.get("num_ready"),
            "sources_skipped": manifest.get("num_skipped"),
            "families": manifest.get("by_family") or {},
            "routes": manifest.get("by_route") or {},
        }
    if stage_key == "stage2":
        return {
            "entries_processed": manifest.get("processed"),
            "entries_skipped": manifest.get("skipped"),
            "html_fallbacks": manifest.get("html_fallbacks"),
            "failures": len(manifest.get("failures") or []),
        }
    if stage_key == "stage3":
        entries = manifest.get("entries") or []
        return {
            "entries_processed": manifest.get("processed"),
            "entries_with_qc": len(entries),
        }
    if stage_key == "stage4":
        counts = manifest.get("source_chunk_counts") or {}
        return {
            "chunks_total": sum(int(v) for v in counts.values()),
            "per_source": dict(counts),
            "config": manifest.get("chunking_config") or {},
        }
    if stage_key == "stage5":
        sources = manifest.get("processed_sources") or []
        items = sum(int(s.get("num_items") or 0) for s in sources)
        embeddings = sum(int(s.get("num_embeddings") or 0) for s in sources)
        return {
            "embed_model": manifest.get("embed_model"),
            "table_text_mode": manifest.get("table_text_mode"),
            "items_total": items,
            "embeddings_total": embeddings,
            "per_source": {s.get("source_id"): int(s.get("num_embeddings") or 0) for s in sources},
        }
    if stage_key == "output":
        return {
            "records": manifest.get("num_records"),
            "excluded": manifest.get("num_excluded"),
            "missing_embeddings": manifest.get("num_missing_embeddings"),
            "embedding_dim": manifest.get("embedding_dim"),
            "collection": manifest.get("collection_name"),
            "table_image_embeddings": manifest.get("num_table_image_embeddings") or 0,
        }
    return {}


def load_snapshot(root: Path | None = None) -> PipelineSnapshot:
    """Read every stage manifest beneath ``root`` and build a snapshot."""
    resolved_root = root or KB_V2_ROOT
    stages: list[StageSnapshot] = []
    for key in _STAGE_KEYS:
        try:
            stage_dir = kb_v2_stage_dir(key)
        except ValueError:
            continue
        manifest_path = stage_dir / "manifest.json"
        manifest = _read_json(manifest_path)
        stages.append(
            StageSnapshot(
                name=key,
                manifest_path=manifest_path,
                created_at=(manifest or {}).get("created_at"),
                metrics=_summarize_stage(key, manifest),
                present=manifest is not None,
            )
        )
    return PipelineSnapshot(stages=stages, root=resolved_root)


# ---------------------------------------------------------------------------
# Rendering — pure functions, no I/O side effects, easy to unit-test.
# ---------------------------------------------------------------------------


def _format_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, dict):
        if not value:
            return "—"
        items = ", ".join(f"{k}: {v}" for k, v in value.items())
        return items
    return str(value)


def _metric_rows(stage: StageSnapshot) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for key, value in stage.metrics.items():
        rows.append((key, _format_cell(value)))
    return rows


def render_mermaid(snapshot: PipelineSnapshot) -> str:
    """Left-to-right flowchart labelling each stage with its headline number."""
    headline: dict[str, str] = {}
    for stage in snapshot.stages:
        m = stage.metrics
        if stage.name == "stage1":
            headline["stage1"] = f"{m.get('sources_ready') or 0} sources ready"
        elif stage.name == "stage2":
            headline["stage2"] = f"{m.get('entries_processed') or 0} entries parsed"
        elif stage.name == "stage3":
            headline["stage3"] = f"{m.get('entries_processed') or 0} handled"
        elif stage.name == "stage4":
            headline["stage4"] = f"{m.get('chunks_total') or 0:,} chunks"
        elif stage.name == "stage5":
            headline["stage5"] = f"{m.get('embeddings_total') or 0:,} vectors"
        elif stage.name == "output":
            headline["output"] = f"{m.get('records') or 0:,} records in Qdrant"

    def node(node_id: str, title: str, sub: str, present: bool) -> str:
        marker = "" if present else " (missing)"
        return f'{node_id}["{title}<br/>{sub}{marker}"]'

    nodes = {
        "S1": ("Classify", headline.get("stage1", "")),
        "S2": ("Layout", headline.get("stage2", "")),
        "S3": ("Handled", headline.get("stage3", "")),
        "S4": ("Chunk", headline.get("stage4", "")),
        "S5": ("Embed", headline.get("stage5", "")),
        "OUT": ("Qdrant index", headline.get("output", "")),
    }
    present_by_key = {stage.name: stage.present for stage in snapshot.stages}
    order = [
        ("S1", "stage1"),
        ("S2", "stage2"),
        ("S3", "stage3"),
        ("S4", "stage4"),
        ("S5", "stage5"),
        ("OUT", "output"),
    ]
    lines = ["flowchart LR"]
    for node_id, key in order:
        title, sub = nodes[node_id]
        lines.append("    " + node(node_id, title, sub, present_by_key.get(key, False)))
    for (a, _), (b, _) in zip(order, order[1:]):
        lines.append(f"    {a} --> {b}")
    return "\n".join(lines)


def render_markdown(snapshot: PipelineSnapshot, *, now: _dt.datetime | None = None) -> str:
    """Full Markdown report (Mermaid + per-stage details)."""
    now = now or _dt.datetime.now(_dt.timezone.utc)
    lines: list[str] = [
        f"# KB Ingest Pipeline — {now.strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        f"Source root: `{snapshot.root}`",
        "",
        "```mermaid",
        render_mermaid(snapshot),
        "```",
        "",
        "## Per-stage status",
        "",
        "| Stage | Present | Last run | Key metrics |",
        "| --- | :---: | --- | --- |",
    ]
    for stage in snapshot.stages:
        display = _DISPLAY_NAMES.get(stage.name, stage.name)
        present = "✓" if stage.present else "·"
        created = stage.created_at or "—"
        metrics = _metric_rows(stage)
        metric_text = "; ".join(f"**{k}**: {v}" for k, v in metrics) if metrics else "—"
        lines.append(f"| {display} | {present} | {created} | {metric_text} |")

    stage4 = snapshot.by_name("stage4")
    if stage4 and stage4.metrics.get("per_source"):
        lines += ["", "### Chunks per source (Stage 4)", "", "| Source | Chunks |", "| --- | ---: |"]
        for src, count in sorted(stage4.metrics["per_source"].items(), key=lambda kv: -int(kv[1] or 0)):
            lines.append(f"| {src} | {int(count or 0):,} |")

    stage5 = snapshot.by_name("stage5")
    if stage5 and stage5.metrics.get("per_source"):
        lines += ["", "### Embeddings per source (Stage 5)", "", "| Source | Vectors |", "| --- | ---: |"]
        for src, count in sorted(stage5.metrics["per_source"].items(), key=lambda kv: -int(kv[1] or 0)):
            lines.append(f"| {src} | {int(count or 0):,} |")

    return "\n".join(lines) + "\n"


def _print_rich_summary(snapshot: PipelineSnapshot) -> None:
    """Tier 1 — rich CLI summary at end of ingest run."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="KB Ingest Pipeline")
    table.add_column("Stage", style="cyan")
    table.add_column("Status", justify="center")
    table.add_column("Last run", style="dim")
    table.add_column("Metrics")

    for stage in snapshot.stages:
        display = _DISPLAY_NAMES.get(stage.name, stage.name)
        status = "[green]ok[/]" if stage.present else "[yellow]missing[/]"
        created = stage.created_at or "—"
        rows = _metric_rows(stage)
        metric_text = "\n".join(f"{k}: {v}" for k, v in rows) if rows else "—"
        table.add_row(display, status, created, metric_text)

    console.print(table)


def _default_report_path() -> Path:
    today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")
    return Path("reports") / f"ingest_{today}.md"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "Write a Markdown report (with Mermaid flowchart) to this path. "
            "Default: reports/ingest_YYYYMMDD.md when --write-report is given."
        ),
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the Markdown report even if --report is not specified.",
    )
    parser.add_argument(
        "--no-cli",
        action="store_true",
        help="Suppress the rich CLI summary (useful when only a report is wanted).",
    )
    parser.add_argument(
        "--kb-root",
        type=Path,
        default=None,
        help="Override KB_V2_ROOT (default: derived from surgagent layout).",
    )
    args = parser.parse_args(argv)

    snapshot = load_snapshot(root=args.kb_root)
    if not args.no_cli:
        _print_rich_summary(snapshot)

    if args.report or args.write_report:
        out_path = args.report or _default_report_path()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_markdown(snapshot), encoding="utf-8")
        print(f"Wrote report: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
