"""Knowledge-base ingest API, loaded only when an ingest feature is requested.

The runtime imports lightweight submodules such as ``purge``. Importing those
must not require optional PDF/HTML ingestion dependencies.
"""

from importlib import import_module

__all__ = [
    "ClassifiedSource",
    "PUBLIC_STAGE_ORDER",
    "TypedElement",
    "build_index",
    "build_stage_output_index",
    "classify_sources",
    "purge_records",
    "run_stage1_classification",
    "run_stage2_layout",
    "run_stage3_visual_handling",
    "run_stage4_chunking",
    "run_stage5_metadata_embedding",
    "run_table_image_backfill",
    "run_purge",
]

_MODULES = {name: "staged_pipeline" for name in __all__}
_MODULES.update({
    "build_index": "index",
    "purge_records": "purge",
    "run_purge": "purge",
    "run_table_image_backfill": "table_image_backfill",
})


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
    globals()[name] = value
    return value
