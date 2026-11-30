# Benchmark data root

`data/` is the default `--data-path` of every script. Git tracks only what defines the
benchmark's prompts and splits. Task records and media are built locally from the original
datasets and stay untracked (see [`../docs/reproduce.md`](../docs/reproduce.md)).

| Path | Tracked | Contents |
|---|---|---|
| `<dataset>/templates/<task>.txt` | yes | Task prompt templates used for Stage II (and part of Stage I; see `docs/known_issues.md`, item 3) |
| `<dataset>/labels/<task>.txt` | yes | Label spaces substituted into the templates |
| `splits/surgknowbench_hard_ids.jsonl` | yes | The 952 SurgKnowBench-Hard episode ids (`id`, `dataset`, `task`) |
| `manifests/paper-{full,hard}.jsonl`, `catalog.json` | yes | SHA-256, byte size and record count of each task file used in the paper |
| `<dataset>/test/<task>.jsonl` | no | Full test split, written by `scripts/preprocess/` |
| `<dataset>/test/<task>_hard.jsonl` | no | Hard split, written by `scripts/build_hard_from_ids.py` |
| `<dataset>/frames/…`, `<dataset>/videos/…` | no | Extracted frames referenced by the records |

## Record format

One JSON object per line (illustrative values):

```json
{"id": "cholect50-tool_detection-test-VID00-000001",
 "answer": ["grasper", "hook"],
 "media": [{"kind": "image", "role": "primary", "path": "cholect50/videos/VID00/000001.png",
            "mime_type": "image/png", "frame_index": 1, "timestamp_sec": 1.0}],
 "metadata": {"dataset": "cholect50", "task": "tool_detection", "task_level": "L1", "split": "test",
              "video_id": "VID00", "frame_id": 1, "surgery_type": "laparoscopic cholecystectomy"}}
```

`media[].path` is relative to the data root. Multi-frame tasks (CVS, skill) list several images
in temporal order. The prompt is built at load time from `templates/<task>.txt`, with
`{labels}` and `{surgery_type}` filled in.

## Verifying a local build

```sh
python scripts/build_hard_from_ids.py --data-path data --verify
python tools/data_registry.py verify --root data
```

Both commands compare the local files with the checksums of the paper's task files. A mismatch
means the records differ from the paper's: for example, a different annotation release, or
`--align-frames-to-seconds` for PitVis, which intentionally changes the PitVis media
(`docs/known_issues.md`, item 1).

The catalog and manifests only describe files; they are not a data license. Each source
dataset keeps its original terms (paper, App. G).
