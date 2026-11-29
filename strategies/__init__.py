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
    breakout_range_bands,
    donchian_channels,
    ema,
    ema_ribbon_alignment,
    keltner_channels,
    macd,
    pullback_depth_ratio,
    roc,
    rsi,
    sma,
    stochastic,
    true_range,
    volatility_squeeze,
    volume_surge_ratio,
)
from .mean_reversion import MeanReversionStrategy
from .ema_trend import EmaTrendStrategy
from .donchian_breakout import DonchianBreakoutStrategy
from .rsi_bollinger_range import RsiBollingerRangeStrategy
from .sr_box_range import SupportResistanceBoxStrategy
from .macd_momentum import MacdRocMomentumStrategy
from .squeeze_momentum import VolatilitySqueezeMomentumStrategy
from .atr_volume_breakout import AtrVolumeBreakoutStrategy
from .pending_stop_breakout import PendingStopBreakoutStrategy
from .ema_rsi_pullback import EmaRsiPullbackStrategy
from .limit_ema_pullback import LimitEmaPullbackStrategy

# Tự động đăng ký các chiến lược chuẩn vào Registry
StrategyRegistry.register("mean_reversion", MeanReversionStrategy)
StrategyRegistry.register("ema_trend", EmaTrendStrategy)
StrategyRegistry.register("donchian_breakout", DonchianBreakoutStrategy)
StrategyRegistry.register("rsi_bollinger_range", RsiBollingerRangeStrategy)
StrategyRegistry.register("sr_box_range", SupportResistanceBoxStrategy)
StrategyRegistry.register("macd_momentum", MacdRocMomentumStrategy)
StrategyRegistry.register("squeeze_momentum", VolatilitySqueezeMomentumStrategy)
StrategyRegistry.register("atr_volume_breakout", AtrVolumeBreakoutStrategy)
StrategyRegistry.register("pending_stop_breakout", PendingStopBreakoutStrategy)
StrategyRegistry.register("ema_rsi_pullback", EmaRsiPullbackStrategy)
StrategyRegistry.register("limit_ema_pullback", LimitEmaPullbackStrategy)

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
    "roc",
    "macd",
    "volatility_squeeze",
    "volume_surge_ratio",
    "breakout_range_bands",
    "pullback_depth_ratio",
    "ema_ribbon_alignment",
    "MeanReversionStrategy",
    "EmaTrendStrategy",
    "DonchianBreakoutStrategy",
    "RsiBollingerRangeStrategy",
    "SupportResistanceBoxStrategy",
    "MacdRocMomentumStrategy",
    "VolatilitySqueezeMomentumStrategy",
    "AtrVolumeBreakoutStrategy",
    "PendingStopBreakoutStrategy",
    "EmaRsiPullbackStrategy",
    "LimitEmaPullbackStrategy",
]
