"""Versioned default configurations, included in the installed distribution."""

# Condition profiles under configs/conditions/<name>.yaml. The runners and the
# environment accept exactly these names. The C2-* profiles are the retrieval
# ablations of the paper: SurgWiki-Open, per-source budget 1 and 3, and C2
# without the case_record source.
CONDITIONS: tuple[str, ...] = (
    "C0",
    "C1",
    "C2",
    "C2R",
    "C3",
    "C4",
    "C-Full",
    "C2-Open",
    "C2-Budget1",
    "C2-Budget3",
    "C2-NoCase",
)
