"""Unified path and checkpoint resolution (local Windows/Linux & Colab)."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    ckpt_dir: Path
    runs_dir: Path

    def resolve_ckpt(self, filename: str) -> Path:
        for cand in (
            self.ckpt_dir / "v4" / filename,
            self.ckpt_dir / "causal_v2" / filename,
            self.ckpt_dir / "v2_production" / filename,
            self.ckpt_dir / filename,
        ):
            if cand.exists():
                return cand
        return self.ckpt_dir / "v2_production" / filename

    @property
    def rbp263_v4_ckpt(self) -> Path:
        return self.resolve_ckpt("rbp263_v4_spatial_best_ema.pt")

    @property
    def causal_apa_v4_ckpt(self) -> Path:
        return self.resolve_ckpt("causal_apa_v4_ensemble.pt")

    @property
    def causal_apa_v4_2_ckpt(self) -> Path:
        return self.resolve_ckpt("causal_apa_v4_2_ensemble.pt")

    @property
    def unified_route_ac_ckpt(self) -> Path:
        return self.resolve_ckpt("immunoaso_unified_best_ema.pt")

    @property
    def rbp_v2_ckpt(self) -> Path:
        return self.resolve_ckpt("rbp100_foundation_backbone.pt")

    @property
    def rbp_v3_ckpt(self) -> Path:
        return self.resolve_ckpt("rbp126_v3_1024nt_backbone.pt")

    @property
    def apa_v2_ckpt(self) -> Path:
        return self.resolve_ckpt("best_v2_rbp126_gene_apa.pt")

    @property
    def apa_v3_ckpt(self) -> Path:
        return self.resolve_ckpt("best_v3_rbp126_1024nt_gene_apa.pt")

    @property
    def lgbm_chem_ckpt(self) -> Path:
        return self.resolve_ckpt("milestone1_v3_lgbm.pkl")

    @property
    def tlr78_ckpt(self) -> Path:
        return self.resolve_ckpt("tlr78_real_model.pkl")


def get_paths(project_root: Optional[str] = None) -> ProjectPaths:
    if project_root:
        root = Path(project_root).resolve()
    elif os.environ.get("IMMUNOASO_ROOT"):
        root = Path(os.environ["IMMUNOASO_ROOT"]).resolve()
    elif Path("/content/immuno_apa_design").exists():
        root = Path("/content/immuno_apa_design")
    else:
        root = Path(__file__).resolve().parent.parent

    return ProjectPaths(
        root=root,
        data_dir=root / "data_raw",
        ckpt_dir=root / "checkpoints",
        runs_dir=root / "runs" / "v2_production",
    )
