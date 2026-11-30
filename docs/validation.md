# Release validation

## Automated (CI, every push)

`.github/workflows/ci.yml` runs on Python 3.12 with the minimal install
(`pip install -e '.[openai,toolbox]'`):

- `tools/validate_repo.py`: catalog and manifest totals, provenance record, tracked-file
  hygiene (no credentials, `.env` files, large files or local data);
- the full test suite; tests that need optional extras or built task data skip with a reason;
- a syntax check of `scripts/reproduce/*.sh`;
- a wheel build, then the installed CLIs and environment run from outside the checkout.

Local results on 2026-11-30: 661 passed, 59 skipped with the minimal install (Python 3.12);
699 passed, 45 skipped, 1 expected failure in the environment used for the paper runs
(Python 3.10 with the `kb` and `vllm` extras).

## Against the paper's archived inputs and outputs (manual, 2026-11-30)

These checks need the authors' archive of the paper runs and the original datasets. The
results are summarized in [`known_issues.md`](known_issues.md), item 9:

- Stage II requests rendered by this code against the logged requests, with a mock
  OpenAI-compatible server;
- every metric file re-scored from the saved outputs;
- the paper tables regenerated from the metric files;
- SurgKnowBench-Hard rebuilt from the released ids and checked against the SHA-256 manifest;
- dataset builders re-run where the raw annotations were available.
