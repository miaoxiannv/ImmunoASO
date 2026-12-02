"""ImmunoASO-Design v3.0 — Modular Python + C++17/OpenMP Package."""
from immunoaso.config import ProjectPaths, get_paths
from immunoaso.accel import (
    has_cpp_accel,
    scan_offtargets_2bit,
    nsga2_rank_crowding,
    chem_feat_batch_105,
    tlr78_3mer_feat_batch,
)

__version__ = "3.0.0"
__all__ = [
    "__version__",
    "ProjectPaths",
    "get_paths",
    "has_cpp_accel",
    "scan_offtargets_2bit",
    "nsga2_rank_crowding",
    "chem_feat_batch_105",
    "tlr78_3mer_feat_batch",
]
