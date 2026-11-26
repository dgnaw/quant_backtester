"""Result serialization and artifact bundle persistence utilities (J4)."""

from .exporter import export_result_bundle, load_result_bundle
from .serializer import (
    config_from_dict,
    config_from_json,
    config_to_dict,
    config_to_json,
    dataframe_to_records,
    result_to_dict,
    result_to_json,
    sanitize_for_json,
    trades_to_csv,
    trades_to_json,
    trades_to_records,
)

__all__ = [
    "sanitize_for_json",
    "dataframe_to_records",
    "config_to_dict",
    "config_from_dict",
    "config_to_json",
    "config_from_json",
    "trades_to_records",
    "trades_to_json",
    "trades_to_csv",
    "result_to_dict",
    "result_to_json",
    "export_result_bundle",
    "load_result_bundle",
]
