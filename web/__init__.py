"""QuantBacktester Pro Web UI & REST API package."""

from .app import create_app
from .data_sources import DatasetStore, generate_synthetic_multi_regime
from .service_adapter import QuantWebAdapter

__all__ = [
    "create_app",
    "DatasetStore",
    "QuantWebAdapter",
    "generate_synthetic_multi_regime",
]
