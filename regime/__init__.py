"""Regime Detection, Strategy Selection Training, and Adaptive Meta-Strategy Execution."""

from .adaptive_strategy import RegimeAdaptiveStrategy
from .detector import BaseRegimeDetector, CausalRegimeDetector
from .models import (
    CandidateStrategySpec,
    MarketRegime,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyEntry,
    RegimePolicyMap,
    RegimeSnapshot,
    TransitionPolicy,
)
from .trainer import (
    RegimeStrategyTrainer,
    RegimeTrainerConfig,
    default_strategy_candidates,
)
from .walk_forward import (
    RegimeWalkForwardFold,
    RegimeWalkForwardResult,
    run_regime_adaptive_walk_forward,
)
from .weekly_report import (
    WeeklyRegimeReport,
    WeeklyReportConfig,
    generate_weekly_regime_report,
    list_saved_weekly_reports,
    summarize_multi_week_reports,
)

__all__ = [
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
    "WeeklyReportConfig",
    "WeeklyRegimeReport",
    "generate_weekly_regime_report",
    "list_saved_weekly_reports",
    "summarize_multi_week_reports",
]
