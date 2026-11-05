"""Build a synthetic pilot KnowledgeBase for local tests."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

# Allow running as: `python3 surgagent/knowledge_base/pilot/build_pilot.py`
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from surgagent.knowledge_base.surgknow import (
    CaseContent,
    Granularity,
    KnowledgeBase,
    KnowledgeType,
    KnowledgeUnit,
    Modality,
    SourceType,
    TextContent,
    VideoContent,
    make_unit_id,
)


def generate_synthetic_units(
    min_per_source: int = 50,
    procedure: str = "cholecystectomy",
) -> list[KnowledgeUnit]:
    units: list[KnowledgeUnit] = []
    phases = [
        "preparation",
        "dissection",
        "clipping cutting",
        "gallbladder retrieval",
        "closure",
    ]
    for i in range(min_per_source):
        phase = phases[i % len(phases)]

        guideline = KnowledgeUnit(
            id=make_unit_id(),
            source_type=SourceType.GUIDELINE,
            modality=Modality.TEXT,
            knowledge_type=KnowledgeType.DECLARATIVE,
            procedure=[procedure],
            phase=[phase],
            granularity=Granularity.PARAGRAPH,
            parent_id=None,
            summary=(
                f"Guideline note {i + 1}: safe trocar placement in laparoscopic "
                f"{procedure} emphasizes entry angle, abdominal wall elevation, and "
                "verification of intraperitoneal access before instrument deployment."
            ),
            content=TextContent(
                raw=(
                    "Detailed recommendation for trocar placement includes choosing a "
                    "stable camera port, confirming pneumoperitoneum, and avoiding "
                    "vascular structures in the abdominal wall."
                )
            ),
            keywords=["trocar", "placement", "safety", "entry", procedure],
        )
        setattr(guideline, "quality", 0.95)
        units.append(guideline)

        textbook = KnowledgeUnit(
            id=make_unit_id(),
            source_type=SourceType.TEXTBOOK,
            modality=Modality.TEXT,
            knowledge_type=KnowledgeType.DECLARATIVE,
            procedure=[procedure],
            phase=[phase],
            granularity=Granularity.PARAGRAPH,
            parent_id=None,
            summary=(
                f"Textbook concept {i + 1}: trocar geometry and port triangulation for "
                f"{procedure} improve instrument ergonomics and reduce tissue trauma."
            ),
            content=TextContent(
                raw=(
                    "Port triangulation is planned around the target anatomy so the "
                    "camera and working instruments maintain stable visual alignment."
                )
            ),
            keywords=["trocar", "triangulation", "ergonomics", "port", procedure],
        )
        setattr(textbook, "quality", 0.93)
        units.append(textbook)

        video = KnowledgeUnit(
            id=make_unit_id(),
            source_type=SourceType.TUTORIAL_VIDEO,
            modality=Modality.VIDEO_SEGMENT,
            knowledge_type=KnowledgeType.PROCEDURAL,
            procedure=[procedure],
            phase=[phase],
            granularity=Granularity.VIDEO_CLIP,
            parent_id=None,
            summary=(
                f"Tutorial segment {i + 1}: the narrator demonstrates trocar placement "
                f"and phased exposure strategy in laparoscopic {procedure}."
            ),
            content=VideoContent(
                url=f"https://example.org/video/{i + 1}",
                start_sec=float(i * 12),
                end_sec=float(i * 12 + 10),
                transcript=(
                    "Insert the camera trocar under direct control, then align "
                    "working ports for dissection and clipping."
                ),
                frame_ids=[f"frame_{i:05d}"],
            ),
            keywords=["trocar", "tutorial", "video", "dissection", procedure],
        )
        setattr(video, "quality", 0.9)
        units.append(video)

        case = KnowledgeUnit(
            id=make_unit_id(),
            source_type=SourceType.CASE_RECORD,
            modality=Modality.TEXT,
            knowledge_type=KnowledgeType.CONDITIONAL,
            procedure=[procedure],
            phase=[phase],
            granularity=Granularity.CASE,
            parent_id=None,
            summary=(
                f"Case record {i + 1}: difficult exposure during {procedure} required "
                "adjusted trocar position and a staged clipping approach."
            ),
            content=CaseContent(
                procedure=f"laparoscopic {procedure}",
                phase_sequence=[phase, "clipping cutting", "closure"],
                instrument_log=["camera trocar", "grasper", "clip applier"],
                outcome="Procedure completed safely with no bile leak.",
                complication_flag=(i % 9 == 0),
            ),
            keywords=["case", "trocar", "clipping", "outcome", procedure],
        )
        setattr(case, "quality", 0.88)
        units.append(case)

    return units


def build_pilot_kb(
    output_path: str | Path = "surgagent/knowledge_base/pilot/cholecystectomy_kb.pkl",
    min_per_source: int = 50,
) -> Path:
    units = generate_synthetic_units(min_per_source=min_per_source)
    kb = KnowledgeBase(config={"units": units, "alpha": 0.7})

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        pickle.dump(kb, handle)
    return out


if __name__ == "__main__":
    path = build_pilot_kb()
    print(f"Pilot KB written to: {path}")
