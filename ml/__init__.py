"""Meta-Labeling ML Filter package (pure NumPy/Pandas, zero external ML dependencies)."""

from .meta_labeling import (
    META_FEATURE_NAMES,
    MetaFilteredStrategy,
    MetaLabelConfig,
    MetaLabelModel,
    compute_meta_feature_frame,
    compute_triple_barrier_labels,
    extract_meta_features,
    train_meta_label_model,
)

__all__ = [
    "META_FEATURE_NAMES",
    "MetaLabelConfig",
    "MetaLabelModel",
    "MetaFilteredStrategy",
    "compute_meta_feature_frame",
    "extract_meta_features",
    "compute_triple_barrier_labels",
    "train_meta_label_model",
]
