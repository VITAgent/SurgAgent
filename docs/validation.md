# Bootstrap validation — 2026-11-05

- Python 3.12.12 on macOS: 153 tests passed in the CI CPU subset.
- Package build succeeded. A fresh environment installed the wheel, independently of the editable source checkout.
- Both installed CLI help commands succeeded from a directory outside the repository.
- The installed wheel loaded its packaged C1/V0 configuration and completed a synthetic submit episode with reward 1.0.
- Data manifests index 19 full-test JSONL files (376,602 records) and 17 hard-set JSONL files (952 records), with SHA-256 hashes and byte counts generated read-only on the source server. No task contents or media were transferred.
- Repository checks validated manifest totals, source provenance, tracked-file sizes and high-confidence credential patterns. Such pattern checks are not an exhaustive security audit.

The CI workflow repeats the CPU subset, metadata validation, wheel build and installed entry-point checks on Ubuntu. The complete original test suite, real model APIs, GPU perception, full KB ingestion and paper experiment reproduction have not been certified by these checks.
