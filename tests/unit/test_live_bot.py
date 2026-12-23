"""Comprehensive unit tests for quant_backtester.live_bot (On-Demand MT5 Auto-Trading Bot)."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quant_backtester.execution.boundary import (
    ExecutionEnvironment,
    LiveBrokerGateway,
    LiveExecutionBoundaryError,
    assert_backtest_execution_only,
)
from quant_backtester.live_bot import (
    AutoBotRunner,
    BotConfig,
    BotMode,
    MT5BrokerGateway,
    PaperBrokerGateway,
    SafetyConfig,
    SafetyRiskGuard,
)
from quant_backtester.live_bot.mt5_exec_worker import execute_worker_command


# =============================================================================
# Helpers & Mocks
# =============================================================================


class _FakeAdapter:
    """Deterministic adapter double for AutoBotRunner lifecycle testing."""

    def __init__(
        self,
        *,
        telegram_cfg: dict[str, Any] | None = None,
        policies: list[dict[str, Any]] | None = None,
    ) -> None:
        self.current_scan: dict[str, Any] = {
            "signal": {
                "action": "WAIT",
                "bar_time": "2026-12-22T10:00:00+00:00",
                "bar_close": 3650.0,
                "bar_high": 3652.0,
                "bar_low": 3648.0,
                "regime": "TREND_UP",
                "strategy_name": "ema_rsi_pullback",
            },
            "recent_signals": [],
        }
        self.scan_calls: list[dict[str, Any]] = []
        self._telegram_cfg = telegram_cfg or {}
        self._policies = policies or [{"policy_id": "POL-TEST0001"}]

    def list_saved_policies(self) -> list[dict[str, Any]]:
        return list(self._policies)

    def _read_telegram_raw(self) -> dict[str, Any]:
        return dict(self._telegram_cfg)

    def scan_live_signal(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.scan_calls.append(dict(payload))
        return dict(self.current_scan)


def _make_signal_scan(
    *,
    action: str,
    bar_time: str,
    close: float = 3650.0,
    high: float | None = None,
    low: float | None = None,
    exit_signal_type: str | None = None,
    sl: float | None = None,
    tp: float | None = None,
    recent_signals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    trade_plan = None
    if action in {"BUY", "SELL"}:
        trade_plan = {
            "direction": "LONG" if action == "BUY" else "SHORT",
            "entry_price": close,
            "stop_loss_price": sl,
            "take_profit_price": tp,
        }
    return {
        "signal": {
            "action": action,
            "bar_time": bar_time,
            "bar_close": close,
            "bar_high": high if high is not None else close + 1.5,
            "bar_low": low if low is not None else close - 1.5,
            "exit_signal_type": exit_signal_type,
            "trade_plan": trade_plan,
            "regime": "TREND_UP",
            "strategy_name": "ema_rsi_pullback",
        },
        "recent_signals": list(recent_signals or []),
    }


class _FakeMT5Module:
    """In-memory MetaTrader5 API stub for testing standalone mt5_exec_worker."""

    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2

    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0

    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2

    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_INVALID_FILL = 10030

    def __init__(
        self,
        *,
        trade_mode: int = 0,
        currency: str = "USC",
        server: str = "Exness-MT5Trial",
        balance: float = 1000.0,
        equity: float = 1000.0,
        trade_allowed: bool = True,
        available_symbols: set[str] | None = None,
        positions: list[Any] | None = None,
        reject_first_fill_mode: int | None = None,
    ) -> None:
        self._trade_mode = trade_mode
        self._currency = currency
        self._server = server
        self._balance = balance
        self._equity = equity
        self._trade_allowed = trade_allowed
        self._available_symbols = available_symbols or {"XAUUSDc"}
        self._positions = list(positions or [])
        self._reject_first_fill_mode = reject_first_fill_mode
        self.sent_requests: list[dict[str, Any]] = []
        self.shutdown_called = False

    def initialize(self) -> bool:
        return True

    def shutdown(self) -> None:
        self.shutdown_called = True

    def last_error(self) -> tuple[int, str]:
        return (1, "OK")

    def terminal_info(self) -> Any:
        return SimpleNamespace(connected=True, trade_allowed=self._trade_allowed)

    def account_info(self) -> Any:
        return SimpleNamespace(
            login=998877,
            server=self._server,
            trade_mode=self._trade_mode,
            currency=self._currency,
            balance=self._balance,
            equity=self._equity,
            trade_allowed=self._trade_allowed,
        )

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return symbol in self._available_symbols

    def symbol_info(self, symbol: str) -> Any:
        if symbol not in self._available_symbols:
            return None
        return SimpleNamespace(
            point=0.01,
            digits=2,
            spread=18,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            filling_mode=3,  # FOK (1) | IOC (2)
            trade_stops_level=0,
        )

    def symbol_info_tick(self, symbol: str) -> Any:
        if symbol not in self._available_symbols:
            return None
        return SimpleNamespace(bid=3650.00, ask=3650.18)

    def positions_get(self, symbol: str | None = None) -> list[Any]:
        if symbol:
            return [p for p in self._positions if p.symbol == symbol]
        return list(self._positions)

    def order_send(self, request: dict[str, Any]) -> Any:
        self.sent_requests.append(dict(request))
        if (
            self._reject_first_fill_mode is not None
            and request.get("type_filling") == self._reject_first_fill_mode
        ):
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_INVALID_FILL,
                order=0,
                deal=0,
                price=0.0,
                comment="Unsupported filling mode",
            )
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            order=555001,
            deal=777001,
            price=request["price"],
            comment="Request executed",
        )


# =============================================================================
# 1. Execution Environment Boundary Isolation
# =============================================================================


def test_execution_boundary_rejects_paper_and_mt5_gateways(tmp_path: Path) -> None:
    paper = PaperBrokerGateway(tmp_path)
    mt5 = MT5BrokerGateway(worker_runner=lambda p: {"ok": True})

    assert isinstance(paper, LiveBrokerGateway)
    assert isinstance(mt5, LiveBrokerGateway)
    assert paper.execution_environment == ExecutionEnvironment.PAPER
    assert mt5.execution_environment == ExecutionEnvironment.LIVE
    assert paper.is_live_broker is True
    assert mt5.is_live_broker is True

    with pytest.raises(LiveExecutionBoundaryError):
        assert_backtest_execution_only(PaperBrokerGateway)
    with pytest.raises(LiveExecutionBoundaryError):
        assert_backtest_execution_only(paper)
    with pytest.raises(LiveExecutionBoundaryError):
        assert_backtest_execution_only(MT5BrokerGateway)
    with pytest.raises(LiveExecutionBoundaryError):
        assert_backtest_execution_only(mt5)


# =============================================================================
# 2. BotConfig & SafetyConfig Cent Defaults, Serialization & Validation
# =============================================================================


def test_bot_config_cent_defaults_and_roundtrip() -> None:
    cfg = BotConfig()
    assert cfg.mode == BotMode.PAPER
    assert cfg.dataset_id == "sqlite:XAUUSD_M15"
    assert cfg.mt5_symbol == "XAUUSDc"
    assert cfg.policy_id == ""
    assert cfg.sl_pct == pytest.approx(0.0045)
    assert cfg.tp_pct == pytest.approx(0.011)
    assert cfg.paper_initial_balance_usc == pytest.approx(1000.0)
    assert cfg.paper_currency == "USC"

    assert cfg.safety.fixed_lot == pytest.approx(0.01)
    assert cfg.safety.max_open_positions == 1
    assert cfg.safety.max_daily_loss_pct == pytest.approx(5.0)
    assert cfg.safety.max_daily_trades == 4
    assert cfg.safety.max_spread_points == pytest.approx(450.0)
    assert cfg.safety.magic_number == 202612
    assert cfg.safety.deviation_points == 150
    assert cfg.safety.allow_live_real_money is False
    assert cfg.safety.no_chase_on_start is True
    assert cfg.safety.use_trading_window is False
    assert cfg.safety.window_start_vn == "14:00"
    assert cfg.safety.window_end_vn == "22:30"
    assert cfg.safety.auto_flatten_at_end is False

    custom = BotConfig(
        mode=BotMode.DEMO,
        mt5_symbol="XAUUSDm",
        policy_id="POL-ABC12345",
        sl_pct=0.005,
        tp_pct=0.012,
        poll_interval_sec=15,
        safety=SafetyConfig(
            fixed_lot=0.05,
            max_open_positions=2,
            max_daily_loss_pct=3.5,
            max_daily_trades=6,
            max_spread_points=35.0,
            use_trading_window=True,
            window_start_vn="14:00",
            window_end_vn="02:00",
            auto_flatten_at_end=True,
        ),
    )
    restored = BotConfig.from_dict(custom.to_dict())
    assert restored == custom


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fixed_lot": 0.005},
        {"max_open_positions": 0},
        {"max_daily_loss_pct": 0.0},
        {"max_daily_loss_pct": -2.0},
        {"max_daily_trades": 0},
        {"window_start_vn": "24:00"},
        {"window_start_vn": "9:00"},
        {"window_end_vn": "14:60"},
        {"window_end_vn": "invalid"},
    ],
)
def test_safety_config_validation_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SafetyConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sl_pct": 0.0},
        {"tp_pct": -0.01},
        {"mode": "INVALID_MODE"},
        {"paper_initial_balance_usc": 0.0},
        {"poll_interval_sec": 0},
    ],
)
def test_bot_config_validation_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        BotConfig(**kwargs)


# =============================================================================
# 3. SafetyRiskGuard — ALL Hard Safety Rules
# =============================================================================


def test_risk_guard_kill_switch_and_account_mode_locks(tmp_path: Path) -> None:
    guard = SafetyRiskGuard(tmp_path)
    bar_t = "2026-12-22T10:15:00+00:00"

    # Rule 1: Kill-switch flag file
    guard.activate_kill_switch("EMERGENCY_TEST")
    dec = guard.evaluate_entry(
        BotConfig(),
        signal_bar_time=bar_t,
        account_status={"balance": 1000.0, "account_trade_mode": "PAPER"},
    )
    assert not dec.allowed
    assert dec.code == "KILL_SWITCH_ACTIVE"

    guard.clear_kill_switch()
    assert not guard.is_kill_switch_active()

    # Rule 2a: DEMO mode refuses REAL account
    demo_cfg = BotConfig(mode=BotMode.DEMO)
    dec_mismatch = guard.evaluate_entry(
        demo_cfg,
        signal_bar_time=bar_t,
        account_status={"balance": 1000.0, "account_trade_mode": "REAL"},
    )
    assert not dec_mismatch.allowed
    assert dec_mismatch.code == "ACCOUNT_MODE_MISMATCH"

    dec_demo_ok = guard.evaluate_entry(
        demo_cfg,
        signal_bar_time=bar_t,
        account_status={"balance": 1000.0, "account_trade_mode": "DEMO"},
    )
    assert dec_demo_ok.allowed

    # Rule 2b: LIVE mode requires allow_live_real_money=True
    live_locked = BotConfig(
        mode=BotMode.LIVE,
        safety=SafetyConfig(allow_live_real_money=False),
    )
    dec_live_locked = guard.evaluate_entry(
        live_locked,
        signal_bar_time=bar_t,
        account_status={"balance": 1000.0, "account_trade_mode": "REAL"},
    )
    assert not dec_live_locked.allowed
    assert dec_live_locked.code == "LIVE_LOCK_DISABLED"

    live_unlocked = BotConfig(
        mode=BotMode.LIVE,
        safety=SafetyConfig(allow_live_real_money=True),
    )
    dec_live_ok = guard.evaluate_entry(
        live_unlocked,
        signal_bar_time=bar_t,
        account_status={"balance": 1000.0, "account_trade_mode": "REAL"},
    )
    assert dec_live_ok.allowed


def test_risk_guard_trading_window_daytime_and_overnight(tmp_path: Path) -> None:
    guard = SafetyRiskGuard(tmp_path)
    bar_t = "2026-12-22T10:15:00+00:00"
    acct = {"balance": 1000.0, "account_trade_mode": "PAPER"}

    # Daytime window: 14:00 - 22:30 VN (07:00 - 15:30 UTC)
    day_cfg = BotConfig(
        safety=SafetyConfig(
            use_trading_window=True,
            window_start_vn="14:00",
            window_end_vn="22:30",
            auto_flatten_at_end=True,
        )
    )
    # 07:00 UTC = 14:00 VN (inside)
    t_inside = datetime(2026, 12, 22, 7, 0, tzinfo=timezone.utc)
    assert guard.evaluate_entry(day_cfg, signal_bar_time=bar_t, account_status=acct, now_utc=t_inside).allowed
    assert not guard.is_outside_window_for_flatten(day_cfg, now_utc=t_inside)

    # 15:31 UTC = 22:31 VN (outside)
    t_outside = datetime(2026, 12, 22, 15, 31, tzinfo=timezone.utc)
    dec_out = guard.evaluate_entry(day_cfg, signal_bar_time=bar_t, account_status=acct, now_utc=t_outside)
    assert not dec_out.allowed
    assert dec_out.code == "OUTSIDE_TRADING_WINDOW"
    assert guard.is_outside_window_for_flatten(day_cfg, now_utc=t_outside)

    # Overnight wrap window: 14:00 - 02:00 VN
    night_cfg = BotConfig(
        safety=SafetyConfig(
            use_trading_window=True,
            window_start_vn="14:00",
            window_end_vn="02:00",
            auto_flatten_at_end=True,
        )
    )
    # 18:30 UTC = 01:30 VN (inside overnight range)
    t_night_in = datetime(2026, 12, 22, 18, 30, tzinfo=timezone.utc)
    assert guard.evaluate_entry(night_cfg, signal_bar_time=bar_t, account_status=acct, now_utc=t_night_in).allowed
    assert not guard.is_outside_window_for_flatten(night_cfg, now_utc=t_night_in)

    # 19:05 UTC = 02:05 VN (outside overnight range)
    t_night_out = datetime(2026, 12, 22, 19, 5, tzinfo=timezone.utc)
    dec_night_out = guard.evaluate_entry(
        night_cfg, signal_bar_time=bar_t, account_status=acct, now_utc=t_night_out
    )
    assert not dec_night_out.allowed
    assert dec_night_out.code == "OUTSIDE_TRADING_WINDOW"
    assert guard.is_outside_window_for_flatten(night_cfg, now_utc=t_night_out)


def test_risk_guard_dedup_no_chase_positions_trades_loss_spread_and_rollover(
    tmp_path: Path,
) -> None:
    guard = SafetyRiskGuard(tmp_path)
    cfg = BotConfig(
        safety=SafetyConfig(
            max_open_positions=1,
            max_daily_trades=2,
            max_daily_loss_pct=5.0,
            max_spread_points=50.0,
            no_chase_on_start=True,
        )
    )
    day1 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    acct = {"balance": 1000.0, "account_trade_mode": "PAPER", "spread_points": 20.0}

    # Rule 5: No Chase on Start
    dec_stale = guard.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-22T10:00:00+00:00",
        started_bar_time="2026-12-22T10:00:00+00:00",
        account_status=acct,
        now_utc=day1,
    )
    assert not dec_stale.allowed
    assert dec_stale.code == "STALE_PRE_START_SIGNAL"

    # Rule 4: Duplicate bar dedup (including Z vs +00:00 equivalence)
    guard.record_entry("2026-12-22T10:15:00+00:00", now_utc=day1)
    dec_dup = guard.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-22T10:15:00Z",
        started_bar_time="2026-12-22T10:00:00+00:00",
        account_status=acct,
        now_utc=day1,
    )
    assert not dec_dup.allowed
    assert dec_dup.code == "DUPLICATE_BAR"

    # Rule 6: Max Open Positions
    dec_pos = guard.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-22T10:30:00+00:00",
        started_bar_time="2026-12-22T10:00:00+00:00",
        account_status=acct,
        open_bot_positions=[{"ticket": 1, "profit": 0.0}],
        now_utc=day1,
    )
    assert not dec_pos.allowed
    assert dec_pos.code == "MAX_OPEN_POSITIONS"

    # Rule 8: Max Spread Guard
    dec_spread = guard.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-22T10:30:00+00:00",
        started_bar_time="2026-12-22T10:00:00+00:00",
        account_status=acct,
        spread_points=55.0,
        now_utc=day1,
    )
    assert not dec_spread.allowed
    assert dec_spread.code == "SPREAD_TOO_WIDE"

    # Rule 7a: Max Daily Trades
    guard.record_entry("2026-12-22T10:30:00+00:00", now_utc=day1)
    dec_trades = guard.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-22T10:45:00+00:00",
        started_bar_time="2026-12-22T10:00:00+00:00",
        account_status=acct,
        now_utc=day1,
    )
    assert not dec_trades.allowed
    assert dec_trades.code == "MAX_DAILY_TRADES"

    # Rule 7b: Max Daily Loss circuit breaker (-5% of 1000 USC = -50 USC)
    guard2 = SafetyRiskGuard(tmp_path / "loss_test")
    guard2.record_close(-35.0, now_utc=day1)
    dec_loss = guard2.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-22T11:00:00+00:00",
        account_status={"balance": 1000.0, "account_trade_mode": "PAPER"},
        floating_pnl=-15.0,  # -35 + -15 = -50 USC == -5.0%
        now_utc=day1,
    )
    assert not dec_loss.allowed
    assert dec_loss.code == "MAX_DAILY_LOSS"
    assert guard2.get_state(now_utc=day1).halted_reason == "MAX_DAILY_LOSS"

    # Remains halted later on the same UTC day even with zero floating PnL
    dec_still_halted = guard2.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-22T11:15:00+00:00",
        account_status={"balance": 1000.0, "account_trade_mode": "PAPER"},
        floating_pnl=0.0,
        now_utc=day1 + timedelta(hours=1),
    )
    assert not dec_still_halted.allowed
    assert dec_still_halted.code == "MAX_DAILY_LOSS"

    # Auto-resets counters & daily loss halt when UTC day rolls over
    day2 = datetime(2026, 12, 23, 0, 5, tzinfo=timezone.utc)
    state_day2 = guard2.get_state(now_utc=day2)
    assert state_day2.date_utc == "2026-12-23"
    assert state_day2.trades_today == 0
    assert state_day2.realized_pnl_today == 0.0
    assert state_day2.halted_reason == ""
    dec_day2 = guard2.evaluate_entry(
        cfg,
        signal_bar_time="2026-12-23T00:15:00+00:00",
        account_status={"balance": 965.0, "account_trade_mode": "PAPER"},
        now_utc=day2,
    )
    assert dec_day2.allowed


# =============================================================================
# 4. PaperBrokerGateway — Cent (USC) & USD PnL Math, SL/TP Settlement, Exits
# =============================================================================


def test_paper_broker_cent_pnl_math_and_sl_tp_settlement(tmp_path: Path) -> None:
    broker = PaperBrokerGateway(
        tmp_path,
        initial_balance=1000.0,
        currency="USC",
        symbol="XAUUSDc",
    )
    broker.connect()

    acct0 = broker.get_account_status()
    assert acct0["currency"] == "USC"
    assert acct0["is_cent"] is True
    assert acct0["balance"] == pytest.approx(1000.0)
    assert acct0["balance_usd_equiv"] == pytest.approx(10.0)

    # Open LONG 0.01 lot @ 3650.00, SL = 3633.60 (-16.40), TP = 3690.15 (+40.15)
    o1 = broker.submit_live_order(
        {
            "side": "LONG",
            "symbol": "XAUUSDc",
            "volume": 0.01,
            "price": 3650.00,
            "sl": 3633.60,
            "tp": 3690.15,
            "magic": 202612,
            "bar_time": "2026-12-22T10:00:00+00:00",
        }
    )
    assert o1["ok"] is True

    # Same entry bar mark-to-market must NOT trigger intrabar SL/TP
    settled_same = broker.mark_to_market(
        high=3700.0,
        low=3600.0,
        close=3650.0,
        bar_time="2026-12-22T10:00:00+00:00",
        magic_number=202612,
    )
    assert settled_same == []
    assert len(broker.get_open_positions(202612)) == 1

    # Next bar touches SL (3633.60): -16.40 price * 0.01 lot -> -16.4 USC = -$0.164 USD
    settled_sl = broker.mark_to_market(
        high=3655.0,
        low=3633.0,
        close=3635.0,
        bar_time="2026-12-22T10:15:00+00:00",
        magic_number=202612,
    )
    assert len(settled_sl) == 1
    assert settled_sl[0]["reason"] == "SL_HIT"
    assert settled_sl[0]["exit_price"] == pytest.approx(3633.60)
    assert settled_sl[0]["pnl"] == pytest.approx(-16.4, abs=1e-4)
    assert settled_sl[0]["pnl_usd"] == pytest.approx(-0.164, abs=1e-4)

    acct1 = broker.get_account_status()
    assert acct1["balance"] == pytest.approx(983.6, abs=1e-4)
    assert acct1["balance_usd_equiv"] == pytest.approx(9.836, abs=1e-4)

    # Open SHORT 0.01 lot @ 3640.00, SL = 3656.40, TP = 3623.60 (+16.40 favorable move)
    o2 = broker.submit_live_order(
        {
            "side": "SHORT",
            "symbol": "XAUUSDc",
            "volume": 0.01,
            "price": 3640.00,
            "sl": 3656.40,
            "tp": 3623.60,
            "magic": 202612,
            "bar_time": "2026-12-22T10:30:00+00:00",
        }
    )
    assert o2["ok"] is True

    settled_tp = broker.mark_to_market(
        high=3642.0,
        low=3623.0,
        close=3625.0,
        bar_time="2026-12-22T10:45:00+00:00",
        magic_number=202612,
    )
    assert len(settled_tp) == 1
    assert settled_tp[0]["reason"] == "TP_HIT"
    assert settled_tp[0]["pnl"] == pytest.approx(16.4, abs=1e-4)
    assert settled_tp[0]["pnl_usd"] == pytest.approx(0.164, abs=1e-4)
    assert broker.get_account_status()["balance"] == pytest.approx(1000.0, abs=1e-4)

    # Test EXIT_LONG / EXIT_SHORT selective closing + magic isolation
    broker.submit_live_order(
        {"side": "LONG", "volume": 0.01, "price": 3650.0, "magic": 202612}
    )
    broker.submit_live_order(
        {"side": "SHORT", "volume": 0.01, "price": 3650.0, "magic": 202612}
    )
    broker.submit_live_order(
        {"side": "LONG", "volume": 0.01, "price": 3650.0, "magic": 999999}
    )

    close_long = broker.close_positions(
        magic_number=202612,
        side="EXIT_LONG",
        current_price=3666.40,
        reason="EXIT_LONG",
    )
    assert len(close_long["closed"]) == 1
    assert close_long["closed"][0]["side"] == "LONG"
    assert close_long["closed"][0]["pnl"] == pytest.approx(16.4, abs=1e-4)
    assert len(broker.get_open_positions(202612)) == 1
    assert broker.get_open_positions(202612)[0]["side"] == "SHORT"
    assert len(broker.get_open_positions(999999)) == 1

    close_short = broker.close_positions(
        magic_number=202612,
        side="EXIT_SHORT",
        current_price=3633.60,
        reason="EXIT_SHORT",
    )
    assert len(close_short["closed"]) == 1
    assert close_short["closed"][0]["pnl"] == pytest.approx(16.4, abs=1e-4)
    assert len(broker.get_open_positions(202612)) == 0
    assert len(broker.list_closed_trades(limit=10)) == 4


def test_paper_broker_usd_standard_account_pnl(tmp_path: Path) -> None:
    broker = PaperBrokerGateway(
        tmp_path,
        initial_balance=1000.0,
        currency="USD",
        symbol="XAUUSD",
    )
    broker.submit_live_order(
        {"side": "LONG", "volume": 0.01, "price": 3650.0, "magic": 202612}
    )
    res = broker.close_positions(
        magic_number=202612, side="LONG", current_price=3666.40
    )
    # 0.01 standard lot = 1.0 oz -> 16.4 price move = $16.40 USD
    assert res["closed"][0]["pnl"] == pytest.approx(16.4, abs=1e-4)
    assert res["closed"][0]["pnl_usd"] == pytest.approx(16.4, abs=1e-4)


# =============================================================================
# 5. MT5BrokerGateway & Standalone mt5_exec_worker
# =============================================================================


def test_mt5_exec_worker_has_no_flask_or_web_imports() -> None:
    worker_path = (
        Path(__file__).resolve().parents[2] / "live_bot" / "mt5_exec_worker.py"
    )
    tree = ast.parse(worker_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    for mod in imported:
        assert "flask" not in mod.lower()
        assert "quant_backtester" not in mod.lower()


def test_mt5_broker_gateway_demo_real_lock_and_magic_scoping() -> None:
    calls: list[dict[str, Any]] = []
    mock_mode = {"trade_mode": "REAL"}

    def mock_worker(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        act = payload["action"]
        if act == "health":
            return {
                "ok": True,
                "terminal_connected": True,
                "trade_allowed": True,
                "account_trade_mode": mock_mode["trade_mode"],
                "currency": "USC",
                "is_cent": True,
                "balance": 1000.0,
                "equity": 1000.0,
                "balance_usd_equiv": 10.0,
                "equity_usd_equiv": 10.0,
                "symbol_resolved": "XAUUSDc",
                "spread_points": 18.0,
            }
        if act == "positions":
            return {
                "ok": True,
                "positions": [
                    {"ticket": 101, "magic": 202612, "side": "LONG", "volume": 0.01},
                    {"ticket": 202, "magic": 777777, "side": "SHORT", "volume": 0.05},
                ],
            }
        if act == "open_order":
            return {
                "ok": True,
                "retcode": 10009,
                "order": 888,
                "deal": 999,
                "price": 3650.18,
                "sl": payload["sl"],
                "tp": payload["tp"],
                "volume": payload["volume"],
                "magic": payload["magic"],
            }
        if act == "close_positions":
            return {
                "ok": True,
                "closed": [{"ticket": 101, "magic": payload["magic"], "pnl": 12.5}],
                "errors": [],
                "total_realized_pnl": 12.5,
            }
        return {"ok": False, "error": "unknown"}

    # DEMO gateway rejects REAL account before sending open_order
    demo_broker = MT5BrokerGateway(
        expected_mode=BotMode.DEMO,
        magic_number=202612,
        worker_runner=mock_worker,
    )
    res_blocked = demo_broker.submit_live_order(
        {"side": "LONG", "volume": 0.01, "sl": 3633.6, "tp": 3690.0}
    )
    assert res_blocked["ok"] is False
    assert res_blocked["code"] == "ACCOUNT_MODE_MISMATCH"
    assert all(c["action"] != "open_order" for c in calls)

    # LIVE gateway with allow_live_real_money=False blocks immediately without touching worker
    calls.clear()
    live_locked_broker = MT5BrokerGateway(
        expected_mode=BotMode.LIVE,
        allow_live_real_money=False,
        magic_number=202612,
        worker_runner=mock_worker,
    )
    res_live_blocked = live_locked_broker.submit_live_order(
        {"side": "LONG", "volume": 0.01, "sl": 3633.6, "tp": 3690.0}
    )
    assert res_live_blocked["ok"] is False
    assert res_live_blocked["code"] == "LIVE_LOCK_DISABLED"
    assert calls == []

    # Switching account to DEMO permits open_order and scopes positions/close to magic 202612
    mock_mode["trade_mode"] = "DEMO"
    res_ok = demo_broker.submit_live_order(
        {"side": "LONG", "volume": 0.01, "sl": 3633.6, "tp": 3690.0}
    )
    assert res_ok["ok"] is True
    assert res_ok["order"] == 888

    positions = demo_broker.get_open_positions(202612)
    assert len(positions) == 1
    assert positions[0]["ticket"] == 101

    close_res = demo_broker.close_positions(magic_number=202612, side="LONG", reason="EXIT")
    assert close_res["ok"] is True
    assert calls[-1]["action"] == "close_positions"
    assert calls[-1]["magic"] == 202612
    assert calls[-1]["side"] == "LONG"


def test_mt5_exec_worker_actions_and_filling_fallback() -> None:
    p_bot = SimpleNamespace(
        ticket=101,
        symbol="XAUUSDm",
        type=0,  # BUY
        volume=0.01,
        price_open=3650.0,
        price_current=3655.0,
        sl=3633.6,
        tp=3690.0,
        magic=202612,
        profit=5.0,
        comment="QB",
        time=1766400000,
    )
    p_manual = SimpleNamespace(
        ticket=999,
        symbol="XAUUSDm",
        type=1,  # SELL
        volume=0.10,
        price_open=3650.0,
        price_current=3655.0,
        sl=0.0,
        tp=0.0,
        magic=0,
        profit=-50.0,
        comment="manual",
        time=1766400000,
    )

    # Health with Cent account + symbol fallback XAUUSDc -> XAUUSDm
    fake_mt5 = _FakeMT5Module(
        trade_mode=0,  # DEMO
        currency="USC",
        balance=1000.0,
        equity=1005.0,
        available_symbols={"XAUUSDm"},
        positions=[p_bot, p_manual],
        reject_first_fill_mode=_FakeMT5Module.ORDER_FILLING_IOC,
    )
    health = execute_worker_command(
        {"action": "health", "symbol": "XAUUSDc"}, mt5_module=fake_mt5
    )
    assert health["ok"] is True
    assert health["is_cent"] is True
    assert health["account_trade_mode"] == "DEMO"
    assert health["balance_usd_equiv"] == pytest.approx(10.0)
    assert health["symbol_resolved"] == "XAUUSDm"
    assert health["spread_points"] == pytest.approx(18.0)
    assert fake_mt5.shutdown_called is True

    # Positions strictly filtered by magic
    pos_res = execute_worker_command(
        {"action": "positions", "magic": 202612}, mt5_module=fake_mt5
    )
    assert pos_res["ok"] is True
    assert pos_res["count"] == 1
    assert pos_res["positions"][0]["ticket"] == 101

    # Open order falls back from IOC to FOK when IOC gets INVALID_FILL
    open_res = execute_worker_command(
        {
            "action": "open_order",
            "symbol": "XAUUSDc",
            "side": "BUY",
            "volume": 0.014,
            "sl_pct": 0.0045,
            "tp_pct": 0.011,
            "magic": 202612,
            "expected_mode": "DEMO",
        },
        mt5_module=fake_mt5,
    )
    assert open_res["ok"] is True
    assert open_res["volume"] == pytest.approx(0.01)
    assert len(fake_mt5.sent_requests) == 2
    assert fake_mt5.sent_requests[0]["type_filling"] == _FakeMT5Module.ORDER_FILLING_IOC
    assert fake_mt5.sent_requests[1]["type_filling"] == _FakeMT5Module.ORDER_FILLING_FOK

    # Worker refuses DEMO order on REAL account
    real_mt5 = _FakeMT5Module(trade_mode=2)  # REAL
    denied = execute_worker_command(
        {
            "action": "open_order",
            "symbol": "XAUUSDc",
            "side": "BUY",
            "volume": 0.01,
            "expected_mode": "DEMO",
        },
        mt5_module=real_mt5,
    )
    assert denied["ok"] is False
    assert denied["code"] == "ACCOUNT_MODE_MISMATCH"
    assert real_mt5.sent_requests == []

    # Close positions only closes magic 202612 and never touches manual ticket 999
    close_mt5 = _FakeMT5Module(available_symbols={"XAUUSDm"}, positions=[p_bot, p_manual])
    closed = execute_worker_command(
        {"action": "close_positions", "magic": 202612, "side": "LONG"},
        mt5_module=close_mt5,
    )
    assert closed["ok"] is True
    assert len(closed["closed"]) == 1
    assert closed["closed"][0]["ticket"] == 101
    assert close_mt5.sent_requests[0]["position"] == 101


# =============================================================================
# 6. AutoBotRunner Full Lifecycle Tests
# =============================================================================


def test_runner_full_lifecycle_no_chase_dedup_soft_stop_and_kill_switch(
    tmp_path: Path,
) -> None:
    tg_messages: list[str] = []
    current_now = [datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)]
    adapter = _FakeAdapter(
        telegram_cfg={"bot_token": "tok123", "chat_id": "chat456", "enabled": True}
    )
    # Pre-start stale BUY signal at 10:00
    adapter.current_scan = _make_signal_scan(
        action="BUY",
        bar_time="2026-12-22T10:00:00+00:00",
        close=3650.0,
        sl=3633.6,
        tp=3690.15,
    )

    runner = AutoBotRunner(
        adapter=adapter,
        bot_dir=tmp_path / "bot",
        now_fn=lambda: current_now[0],
        telegram_sender=lambda **kw: tg_messages.append(kw["text"]) or {"ok": True},
    )

    # Plant a stale STOP_BOT.flag to verify start() clears it
    runner.risk_guard.activate_kill_switch("OLD_FLAG")
    assert runner.risk_guard.is_kill_switch_active()

    start_res = runner.start()
    try:
        assert start_res["ok"] is True
        assert start_res["status"]["running"] is True
        assert start_res["status"]["kill_switch_active"] is False
        assert start_res["status"]["started_bar_time"] == "2026-12-22T10:00:00+00:00"

        # Switching mode while running must be rejected
        with pytest.raises(ValueError):
            runner.save_config({"mode": "DEMO"})

        # Tick 1: same bar (10:00) BUY must be blocked by no_chase_on_start
        t1 = runner.run_once()
        assert t1["action_taken"] == "BLOCKED:STALE_PRE_START_SIGNAL"
        assert len(t1["open_positions"]) == 0

        # Tick 2: fresh bar (10:15) HOLD_LONG must NOT open a position
        current_now[0] = datetime(2026, 12, 22, 10, 15, tzinfo=timezone.utc)
        adapter.current_scan = _make_signal_scan(
            action="HOLD_LONG",
            bar_time="2026-12-22T10:15:00+00:00",
            close=3652.0,
        )
        t2 = runner.run_once()
        assert t2["action_taken"] == "NOOP"
        assert len(t2["open_positions"]) == 0

        # Tick 3: fresh bar (10:30) BUY opens paper LONG position
        current_now[0] = datetime(2026, 12, 22, 10, 30, tzinfo=timezone.utc)
        adapter.current_scan = _make_signal_scan(
            action="BUY",
            bar_time="2026-12-22T10:30:00+00:00",
            close=3650.0,
            sl=3633.6,
            tp=3690.15,
        )
        t3 = runner.run_once()
        assert t3["action_taken"] == "OPENED_LONG"
        assert len(t3["open_positions"]) == 1
        assert t3["open_positions"][0]["entry_price"] == pytest.approx(3650.0)

        # Tick 4: re-scanning the SAME bar (10:30) BUY is blocked as DUPLICATE_BAR
        t4 = runner.run_once()
        assert t4["action_taken"] == "BLOCKED:DUPLICATE_BAR"
        assert len(t4["open_positions"]) == 1

        # Request soft-stop while LONG position is open -> stays running in stopping_soft state
        soft_res = runner.stop(soft=True)
        assert soft_res["stopping_soft"] is True
        assert soft_res["status"]["running"] is True
        assert soft_res["status"]["stopping_soft"] is True

        # Tick 5: still WAIT -> stays running waiting for exit
        current_now[0] = datetime(2026, 12, 22, 10, 45, tzinfo=timezone.utc)
        adapter.current_scan = _make_signal_scan(
            action="WAIT",
            bar_time="2026-12-22T10:45:00+00:00",
            close=3660.0,
            high=3662.0,
            low=3655.0,
        )
        t5 = runner.run_once()
        assert t5["action_taken"] == "SOFT_STOP_WAITING"
        assert runner.get_status()["running"] is True
        assert len(t5["open_positions"]) == 1

        # Tick 6: EXIT_LONG arrives -> closes LONG (+16.4 USC) and auto-stops bot!
        current_now[0] = datetime(2026, 12, 22, 11, 0, tzinfo=timezone.utc)
        adapter.current_scan = _make_signal_scan(
            action="EXIT",
            exit_signal_type="EXIT_LONG",
            bar_time="2026-12-22T11:00:00+00:00",
            close=3666.4,
            high=3668.0,
            low=3660.0,
        )
        t6 = runner.run_once()
        assert t6["action_taken"] == "SOFT_STOP_COMPLETED"
        assert len(t6["closed_trades"]) == 1
        assert t6["closed_trades"][0]["pnl"] == pytest.approx(16.4, abs=1e-4)
        assert len(t6["open_positions"]) == 0
        assert runner.get_status()["running"] is False
        assert runner.get_status()["stopping_soft"] is False

        # Restart, open another position, and trigger emergency kill_switch()
        current_now[0] = datetime(2026, 12, 22, 11, 15, tzinfo=timezone.utc)
        adapter.current_scan = _make_signal_scan(
            action="WAIT",
            bar_time="2026-12-22T11:15:00+00:00",
            close=3665.0,
        )
        runner.start()

        current_now[0] = datetime(2026, 12, 22, 11, 30, tzinfo=timezone.utc)
        adapter.current_scan = _make_signal_scan(
            action="SELL",
            bar_time="2026-12-22T11:30:00+00:00",
            close=3665.0,
            sl=3681.5,
            tp=3624.7,
        )
        t7 = runner.run_once()
        assert t7["action_taken"] == "OPENED_SHORT"
        assert len(t7["open_positions"]) == 1

        ks = runner.kill_switch(reason="USER_PANIC_BUTTON")
        assert ks["ok"] is True
        assert len(ks["closed_positions"]) == 1
        assert ks["status"]["running"] is False
        assert ks["status"]["kill_switch_active"] is True
        assert len(ks["status"]["open_positions"]) == 0

        # Subsequent tick while STOP_BOT.flag is active must block any BUY/SELL
        current_now[0] = datetime(2026, 12, 22, 11, 45, tzinfo=timezone.utc)
        adapter.current_scan = _make_signal_scan(
            action="BUY",
            bar_time="2026-12-22T11:45:00+00:00",
            close=3660.0,
            sl=3643.5,
            tp=3700.0,
        )
        t8 = runner.run_once()
        assert t8["action_taken"] == "BLOCKED:KILL_SWITCH_ACTIVE"

        # Verify audit logs, paper trade history, and Telegram notifications
        logs = runner.get_logs(limit=30)
        events = {entry["event"] for entry in logs}
        assert {"BOT_STARTED", "ENTRY_BLOCKED", "ORDER_OPENED", "POSITION_CLOSED", "BOT_SOFT_STOP_COMPLETED", "KILL_SWITCH"}.issubset(events)
        paper_trades = runner.get_paper_trades(limit=10)
        assert len(paper_trades) == 2
        assert any("KILL SWITCH" in m for m in tg_messages)
        assert any("BOT EXECUTED LONG" in m for m in tg_messages)
    finally:
        runner.stop(soft=False)


def test_runner_catchup_exit_and_auto_flatten_at_window_end(tmp_path: Path) -> None:
    current_now = [datetime(2026, 12, 22, 8, 0, tzinfo=timezone.utc)]  # 15:00 VN (inside 14:00-22:30)
    adapter = _FakeAdapter()
    runner = AutoBotRunner(
        adapter=adapter,
        bot_dir=tmp_path / "bot_win",
        now_fn=lambda: current_now[0],
    )
    runner.save_config(
        {
            "safety": {
                "no_chase_on_start": False,
                "use_trading_window": True,
                "window_start_vn": "14:00",
                "window_end_vn": "22:30",
                "auto_flatten_at_end": True,
            }
        }
    )

    # Open LONG inside window
    adapter.current_scan = _make_signal_scan(
        action="BUY",
        bar_time="2026-12-22T08:00:00+00:00",
        close=3650.0,
        sl=3633.6,
        tp=3690.0,
    )
    t1 = runner.run_once()
    assert t1["action_taken"] == "OPENED_LONG"

    # Catch-up EXIT_LONG in recent_signals closes position even if current bar is WAIT
    current_now[0] = datetime(2026, 12, 22, 8, 30, tzinfo=timezone.utc)
    adapter.current_scan = _make_signal_scan(
        action="WAIT",
        bar_time="2026-12-22T08:30:00+00:00",
        close=3660.0,
        high=3662.0,
        low=3655.0,
        recent_signals=[
            {
                "signal_type": "EXIT_LONG",
                "time": "2026-12-22T08:15:00+00:00",
                "price": 3658.0,
            }
        ],
    )
    t2 = runner.run_once()
    assert t2["action_taken"] == "CLOSED"
    assert len(t2["open_positions"]) == 0

    # Open another LONG inside window, then cross 22:30 VN -> auto_flatten closes it
    current_now[0] = datetime(2026, 12, 22, 15, 15, tzinfo=timezone.utc)  # 22:15 VN
    adapter.current_scan = _make_signal_scan(
        action="BUY",
        bar_time="2026-12-22T15:15:00+00:00",
        close=3660.0,
        sl=3643.5,
        tp=3700.0,
    )
    t3 = runner.run_once()
    assert t3["action_taken"] == "OPENED_LONG"

    current_now[0] = datetime(2026, 12, 22, 15, 35, tzinfo=timezone.utc)  # 22:35 VN (outside!)
    adapter.current_scan = _make_signal_scan(
        action="HOLD_LONG",
        bar_time="2026-12-22T15:35:00+00:00",
        close=3664.0,
        high=3666.0,
        low=3660.0,
    )
    t4 = runner.run_once()
    assert t4["action_taken"] == "AUTO_FLATTENED"
    assert len(t4["closed_trades"]) == 1
    assert t4["closed_trades"][0]["reason"] == "AUTO_FLATTEN_WINDOW_END"
    assert len(t4["open_positions"]) == 0


def test_runner_demo_mode_account_lock_and_check_mt5_health(tmp_path: Path) -> None:
    adapter = _FakeAdapter()
    acct_mode = {"value": "REAL"}

    def mock_worker(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["action"] == "health":
            return {
                "ok": True,
                "terminal_connected": True,
                "trade_allowed": True,
                "account_trade_mode": acct_mode["value"],
                "currency": "USC",
                "is_cent": True,
                "balance": 1000.0,
                "equity": 1000.0,
                "balance_usd_equiv": 10.0,
                "equity_usd_equiv": 10.0,
                "symbol_resolved": "XAUUSDc",
                "spread_points": 18.0,
            }
        if payload["action"] == "positions":
            return {"ok": True, "positions": [], "count": 0}
        return {"ok": True}

    runner = AutoBotRunner(
        adapter=adapter,
        bot_dir=tmp_path / "bot_demo",
        broker_factory=lambda cfg, _dir: MT5BrokerGateway(
            symbol=cfg.mt5_symbol,
            expected_mode=cfg.mode,
            allow_live_real_money=cfg.safety.allow_live_real_money,
            magic_number=cfg.safety.magic_number,
            worker_runner=mock_worker,
        ),
    )
    runner.save_config({"mode": "DEMO"})

    # check_mt5_health returns mocked Cent account telemetry
    health = runner.check_mt5_health()
    assert health["ok"] is True
    assert health["is_cent"] is True
    assert health["balance_usd_equiv"] == pytest.approx(10.0)

    # start() in DEMO mode refuses REAL account
    with pytest.raises(ValueError, match="ACCOUNT_MODE_MISMATCH"):
        runner.start()

    # Switching account to DEMO allows start() cleanly
    acct_mode["value"] = "DEMO"
    res = runner.start()
    try:
        assert res["ok"] is True
        assert res["status"]["running"] is True
        assert res["status"]["mode"] == "DEMO"
    finally:
        runner.stop(soft=False)


def test_paper_broker_persistence_across_instances(tmp_path: Path) -> None:
    b1 = PaperBrokerGateway(tmp_path, initial_balance=1000.0, currency="USC", symbol="XAUUSDc")
    b1.submit_live_order({"side": "LONG", "volume": 0.01, "price": 3650.0, "magic": 202612})
    b1.close_positions(magic_number=202612, current_price=3666.4, reason="TP_TEST")
    b1.submit_live_order({"side": "SHORT", "volume": 0.01, "price": 3670.0, "magic": 202612})

    b2 = PaperBrokerGateway(tmp_path, initial_balance=1000.0, currency="USC", symbol="XAUUSDc")
    assert b2.get_account_status()["balance"] == pytest.approx(1016.4, abs=1e-4)
    assert len(b2.get_open_positions(202612)) == 1
    assert b2.get_open_positions(202612)[0]["side"] == "SHORT"
    assert len(b2.list_closed_trades(limit=10)) == 1

