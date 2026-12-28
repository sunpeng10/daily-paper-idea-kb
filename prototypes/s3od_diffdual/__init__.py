"""Progressive v1 (DiffDual-Select) -> v2 (JAFAR-DiffDual) S3OD candidate reranking ablation framework."""

from .adapters import (
    S3ODSample,
    generate_synthetic_s3od_dataset,
    load_manifest_json,
    load_npz_cache,
)
from .evidence import (
    EvidenceBundle,
    JAFARUpsampler,
    agglomerative_region_coherence,
    bilinear_upsample_features,
    compute_boundary_contact,
    compute_ease_g2l_bg_score,
    compute_ease_sr_refinement,
    edge_guided_proxy_upsample,
)
from .metrics import (
    compute_iou,
    compute_mae,
    compute_maxf,
    compute_wf,
    evaluate_selection,
)
from .selector import (
    DiffDualSelector,
    PairDecision,
    SelectorConfig,
    ZScoreCalibrator,
    score_pair_on_diff,
)

__all__ = [
    "DiffDualSelector",
    "EvidenceBundle",
    "JAFARUpsampler",
    "PairDecision",
    "S3ODSample",
    "SelectorConfig",
    "ZScoreCalibrator",
    "agglomerative_region_coherence",
    "bilinear_upsample_features",
    "compute_boundary_contact",
    "compute_ease_g2l_bg_score",
    "compute_ease_sr_refinement",
    "compute_iou",
    "compute_mae",
    "compute_maxf",
    "compute_wf",
    "edge_guided_proxy_upsample",
    "evaluate_selection",
    "generate_synthetic_s3od_dataset",
    "load_manifest_json",
    "load_npz_cache",
    "score_pair_on_diff",
]
