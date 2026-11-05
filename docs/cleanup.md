# Initial repository preparation

The first commit is a fresh import. No existing repository was forked, transferred or rewritten.

## Included

- Runtime packages, environment, benchmark and tests.
- YAML/Jinja configurations.
- Python evaluation, dataset preprocessing, KB preparation and statistics utilities.
- Architecture and usage documentation.

## Excluded

- Raw datasets, image/video frames and trajectory contents.
- Generated KB pickle, Qdrant indexes and licensed KB sources.
- Experiment outputs, annotation judgments, generated reports and exploratory `try_*` scripts.
- Cluster submission/deployment scripts and local-machine instructions.
- Original Git history, machine-specific assistant configuration and uncommitted server changes.

The complete imported/excluded path inventory is in `source_provenance.json`. Its hashes refer to the original source files; subsequent repository changes are tracked by this new repository's Git history.

## Packaging corrections

The original package exposed CLI entry points under `scripts.*` but omitted that package from its wheel. The clean repository includes the command modules and their package marker. The default configuration files are also included as package data so installed environments can resolve their configuration paths outside the source checkout.

The ingest package eagerly loaded its optional HTML/PDF pipeline when the basic runtime imported a lightweight helper. Its public exports now load lazily, and `beautifulsoup4` is declared under `kb-ingest`. This lets the basic CLI work without installing the ingestion stack.

Three inherited test expectations were stale: two assumed the retired default `lookup` tool, and one expected older reminder wording. Validation tests now register their own synthetic tool, and the conversation fixture uses the prompt already present in the imported runtime. No production prompt or tool behavior was changed to make the tests pass. The wrong-type test also now checks the actual parameter error instead of passing on an unknown-tool error.

## Scope

This preparation does not change research task definitions, labels, model prompts, experiment conclusions or agent runtime semantics. The original test suite contains checks for optional services/models and old experiment settings. CI runs a defined CPU-only subset; it does not certify the complete benchmark, GPU backends, or reproduction of the paper.
