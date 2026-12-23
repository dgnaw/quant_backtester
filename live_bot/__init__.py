"""On-Demand MT5 Auto-Trading Bot package (Exness Standard Cent calibrated)."""

from .broker_mt5 import MT5BrokerGateway, find_mt5_python_executable
from .broker_paper import PaperBrokerGateway
from .config import BotConfig, BotMode, SafetyConfig
from .risk_guard import DailyBotState, RiskDecision, SafetyRiskGuard
from .runner import AutoBotRunner

__all__ = [
    "AutoBotRunner",
    "BotConfig",
    "BotMode",
    "DailyBotState",
    "MT5BrokerGateway",
    "PaperBrokerGateway",
    "RiskDecision",
    "SafetyConfig",
    "SafetyRiskGuard",
    "find_mt5_python_executable",
]
