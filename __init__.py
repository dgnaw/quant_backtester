"""Extensible strategy-agnostic OHLC backtesting framework."""
from .config import BacktestConfig, EngineConfig
from .engine import BacktestEngine
from .execution.boundary import (
    ExecutionEnvironment,
    LiveBrokerGateway,
    LiveExecutionBoundaryError,
)
from .execution.registry import ExecutionModelRegistry
from .regime import (
    BaseRegimeDetector,
    CandidateStrategySpec,
    CausalRegimeDetector,
    MarketRegime,
    RegimeAdaptiveStrategy,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyEntry,
    RegimePolicyMap,
    RegimeSnapshot,
    RegimeStrategyTrainer,
    RegimeTrainerConfig,
    RegimeWalkForwardFold,
    RegimeWalkForwardResult,
    TransitionPolicy,
    default_strategy_candidates,
    run_regime_adaptive_walk_forward,
)
from .results import (
    config_from_dict,
    config_from_json,
    config_to_dict,
    config_to_json,
    export_result_bundle,
    load_result_bundle,
    result_to_dict,
    result_to_json,
)
from .runtime import (
    BacktestEventHooks,
    BacktestJob,
    BacktestJobResult,
    BacktestRequest,
    BacktestResponse,
    BacktestService,
    LogLevel,
    ParallelBacktestRunner,
    StructuredLogger,
    run_headless_backtest,
)
from .strategies.atr_volume_breakout import AtrVolumeBreakoutStrategy
from .strategies.donchian_breakout import DonchianBreakoutStrategy
from .strategies.ema_rsi_pullback import EmaRsiPullbackStrategy
from .strategies.ema_trend import EmaTrendStrategy
from .strategies.gap_and_go import GapAndGoStrategy
from .strategies.gap_fade import GapFadeStrategy
from .strategies.limit_ema_pullback import LimitEmaPullbackStrategy
from .strategies.macd_momentum import MacdRocMomentumStrategy
from .strategies.mean_reversion import MeanReversionStrategy
from .strategies.pending_stop_breakout import PendingStopBreakoutStrategy
from .strategies.rsi_bollinger_range import RsiBollingerRangeStrategy
from .strategies.squeeze_momentum import VolatilitySqueezeMomentumStrategy
from .strategies.sr_box_range import SupportResistanceBoxStrategy
from .strategies.vwap_ema_scalper import VwapEmaScalperStrategy
from .strategies.wick_rejection_scalper import WickRejectionScalperStrategy
from .strategies.registry import StrategyRegistry
from .versioning import (
    CONFIG_SCHEMA_VERSION,
    ENGINE_VERSION,
    RESULT_SCHEMA_VERSION,
    VersionInfo,
)

__all__ = [
    "BacktestConfig",
    "EngineConfig",
    "BacktestEngine",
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
    "GapFadeStrategy",
    "GapAndGoStrategy",
    "VwapEmaScalperStrategy",
    "WickRejectionScalperStrategy",
    "StrategyRegistry",
    "MarketRegime",
    "RegimeGranularity",
    "TransitionPolicy",
    "RegimeDetectorConfig",
    "RegimeSnapshot",
    "CandidateStrategySpec",
    "RegimePolicyEntry",
    "RegimePolicyMap",
    "BaseRegimeDetector",
    "CausalRegimeDetector",
    "RegimeTrainerConfig",
    "RegimeStrategyTrainer",
    "default_strategy_candidates",
    "RegimeAdaptiveStrategy",
    "RegimeWalkForwardFold",
    "RegimeWalkForwardResult",
    "run_regime_adaptive_walk_forward",
    "ExecutionModelRegistry",
    "ExecutionEnvironment",
    "LiveBrokerGateway",
    "LiveExecutionBoundaryError",
    "BacktestEventHooks",
    "LogLevel",
    "StructuredLogger",
    "BacktestJob",
    "BacktestJobResult",
    "ParallelBacktestRunner",
    "BacktestRequest",
    "BacktestResponse",
    "BacktestService",
    "run_headless_backtest",
    "config_to_dict",
    "config_from_dict",
    "config_to_json",
    "config_from_json",
    "result_to_dict",
    "result_to_json",
    "export_result_bundle",
    "load_result_bundle",
    "ENGINE_VERSION",
    "CONFIG_SCHEMA_VERSION",
    "RESULT_SCHEMA_VERSION",
    "VersionInfo",
]
