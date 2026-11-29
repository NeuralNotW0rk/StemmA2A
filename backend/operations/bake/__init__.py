"""Bake operation: merges individuals and gratings into a model's weights."""

from .bake import BakeOperation, PROVENANCE_FILE, bake_task, dispatch_bake_operation
from .merge import TIED_OUTPUT_MODES, MergeReport, UnmergeableGratingError, merge_gratings

__all__ = [
    "BakeOperation",
    "PROVENANCE_FILE",
    "bake_task",
    "dispatch_bake_operation",
    "TIED_OUTPUT_MODES",
    "MergeReport",
    "UnmergeableGratingError",
    "merge_gratings",
]
