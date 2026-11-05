# Data registry

`catalog.json` records dataset identity, setting, source and publication status. `manifests/*.jsonl` records each task file's relative path, byte size, record count and SHA-256. No QA content or media is stored here.

## Inventory and verification

```sh
python tools/data_registry.py list
python tools/data_registry.py verify --root /path/to/camera_ready
```

To rebuild manifests against the authorized source, run `tools/index_data.py` on that filesystem with the catalog's dataset id and directory, redirecting stdout to a **new** manifest for review. Do not overwrite an existing published version.

## Local copies

Store downloads under ignored `data/local/`, or on external storage. Paths in the manifest are relative to `camera_ready/`. The task JSONL files refer to media outside this archive; downloading the JSONL files alone does not provide the underlying images/videos.

The archive can be read via the team's existing SSH access. `source_root` and `ssh_host` in the catalog are internal provenance, not public download URLs. Source datasets keep their original access and license conditions.

This catalog starts with the archived full-test and hard-set task definitions. It does not yet index 30 GB of results, all KB contents, or the post-submission data. It is not a complete backup or an assertion that the historical inputs are corrected.
