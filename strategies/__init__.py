from .base import BaseStrategy, Strategy, StrategyMode, StrategySignals
from .context import FillView, StrategyContext
from .parameters import Parameter, ParameterError, ParameterSchema
from .adapters import frame_to_signals
from .translator import SignalTranslator
from .registry import StrategyRegistry
from .indicators import (
    adx,
    atr,
    bollinger_bands,
    donchian_channels,
    ema,
    keltner_channels,
    rsi,
    sma,
    stochastic,
    true_range,
)
from .mean_reversion import MeanReversionStrategy
from .ema_trend import EmaTrendStrategy
from .donchian_breakout import DonchianBreakoutStrategy
from .rsi_bollinger_range import RsiBollingerRangeStrategy
from .sr_box_range import SupportResistanceBoxStrategy

# Tự động đăng ký các chiến lược chuẩn vào Registry
StrategyRegistry.register("mean_reversion", MeanReversionStrategy)
StrategyRegistry.register("ema_trend", EmaTrendStrategy)
StrategyRegistry.register("donchian_breakout", DonchianBreakoutStrategy)
StrategyRegistry.register("rsi_bollinger_range", RsiBollingerRangeStrategy)
StrategyRegistry.register("sr_box_range", SupportResistanceBoxStrategy)

__all__ = [
    "BaseStrategy",
    "Strategy",
    "StrategyMode",
    "StrategySignals",
    "StrategyContext",
    "FillView",
    "Parameter",
    "ParameterSchema",
    "ParameterError",
    "frame_to_signals",
    "SignalTranslator",
    "StrategyRegistry",
    "sma",
    "ema",
    "true_range",
    "atr",
    "adx",
    "donchian_channels",
    "rsi",
    "stochastic",
    "bollinger_bands",
    "keltner_channels",
    "MeanReversionStrategy",
    "EmaTrendStrategy",
    "DonchianBreakoutStrategy",
    "RsiBollingerRangeStrategy",
    "SupportResistanceBoxStrategy",
]
