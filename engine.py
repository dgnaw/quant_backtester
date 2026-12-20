"""Strategy-agnostic event-driven OHLC backtest engine."""
from __future__ import annotations
from dataclasses import replace
import math
from typing import Any
import uuid
import pandas as pd

from .config import EngineConfig, BacktestConfig, PositionMode
from .data.market_data import MarketData
from .strategies.base import Strategy, StrategyMode
from .strategies.context import FillView, StrategyContext
from .strategies.adapters import frame_to_signals
from .strategies.translator import SignalTranslator
from .portfolio.account import Account
from .portfolio.portfolio import Portfolio
from .execution.base import ExecutionModel
from .execution.boundary import assert_backtest_execution_only
from .execution.immediate import ImmediateExecutionModel
from .execution.registry import ExecutionModelRegistry
from .execution.standard import StandardExecutionModel
from .execution.spread import FixedSpreadModel, SpreadModel, ZeroSpreadModel
from .execution.fee import BaseFeeModel, CompositeFeeModel, FixedCommissionModel, PercentageFeeModel, ZeroFeeModel
from .execution.slippage import BaseSlippageModel, FixedSlippageModel, PercentageSlippageModel, ZeroSlippageModel
from .execution.order_manager import OrderManager
from .risk.base import BaseRiskManager, RiskContext
from .risk.simple import SimpleRiskManager
from .models.fill import Fill
from .models.order import ExecutionPhase, Order, OrderIntent, OrderOrigin, OrderSide, OrderStatus, OrderType
from .models.quote import QuoteBar
from .models.result import BacktestResult
from .models.signal import Signal, SignalType
from .runtime.hooks import (
    BacktestEventHooks,
    EquityEventPayload,
    FillEventPayload,
    OrderEventPayload,
    TradeEventPayload,
)
from .runtime.logging import StructuredLogger
from .versioning import build_version_info, compute_data_fingerprint
from .analytics import (
    build_analytics_result,
    build_buy_and_hold_benchmark,
    calculate_metrics,
)


class _RuntimeEventTracker:
    """Lightweight observer emitting J2 hooks and J3 structured logs without mutating engine state."""

    def __init__(
        self,
        run_id: str,
        initial_balance: float,
        hooks: BacktestEventHooks | None,
        logger: StructuredLogger | None,
    ) -> None:
        self.run_id = run_id
        self.hooks = hooks
        self.logger = logger
        self.seen_events_count: int = 0
        self.seen_trades_count: int = 0
        self.order_map: dict[str, Order] = {}
        self.peak_equity: float = float(initial_balance)

    def sync_orders_and_trades(
        self,
        order_manager: OrderManager,
        portfolio: Portfolio,
        *,
        fill: Fill | None = None,
        fill_bar_index: int = 0,
    ) -> None:
        for ord_obj in order_manager.orders:
            self.order_map[ord_obj.order_id] = ord_obj

        new_events = order_manager.events[self.seen_events_count :]
        self.seen_events_count = len(order_manager.events)

        emitted_filled_for_fill = False
        for ev in new_events:
            if ev.event_type == "CREATED":
                continue
            ord_obj = self.order_map.get(ev.order_id)
            if ord_obj is None:
                continue
            if fill is not None and ev.order_id == fill.order_id and ev.event_type == "FILLED":
                emitted_filled_for_fill = True

            if self.hooks is not None and self.hooks.has_order_listeners:
                self.hooks.emit_order(
                    OrderEventPayload(
                        run_id=self.run_id,
                        event_type=ev.event_type,
                        order_id=ord_obj.order_id,
                        symbol=ord_obj.symbol,
                        side=ord_obj.side.name,
                        order_type=ord_obj.order_type.value,
                        status=ev.event_type,
                        quantity=float(ord_obj.quantity),
                        units=float(ord_obj.units),
                        bar_index=int(ev.bar_index),
                        time=ev.timestamp,
                        origin=ord_obj.origin.value,
                        reason=ev.reason or ord_obj.reason,
                        limit_price=ord_obj.limit_price,
                        stop_price=ord_obj.stop_price,
                        metadata=ord_obj.metadata,
                    )
                )

            if self.logger is not None:
                if ev.event_type == "REJECTED":
                    self.logger.warning(
                        "ORDER_REJECTED",
                        f"Order {ord_obj.order_id} rejected: {ev.reason or ord_obj.reject_reason}",
                        run_id=self.run_id,
                        order_id=ord_obj.order_id,
                        symbol=ord_obj.symbol,
                        side=ord_obj.side.value,
                        bar_index=int(ev.bar_index),
                        reason=ev.reason or ord_obj.reject_reason,
                    )
                elif ev.event_type == "PENDING":
                    self.logger.debug(
                        "ORDER_SUBMITTED",
                        f"Order {ord_obj.order_id} submitted ({ord_obj.side.value} {ord_obj.quantity} {ord_obj.symbol})",
                        run_id=self.run_id,
                        order_id=ord_obj.order_id,
                        symbol=ord_obj.symbol,
                        side=ord_obj.side.name,
                        order_type=ord_obj.order_type.value,
                        bar_index=int(ev.bar_index),
                    )
                elif ev.event_type in ("CANCELLED", "EXPIRED"):
                    self.logger.debug(
                        f"ORDER_{ev.event_type}",
                        f"Order {ord_obj.order_id} {ev.event_type.lower()}: {ev.reason}",
                        run_id=self.run_id,
                        order_id=ord_obj.order_id,
                        symbol=ord_obj.symbol,
                        bar_index=int(ev.bar_index),
                        reason=ev.reason,
                    )

        # Custom ExecutionModels (e.g. ImmediateExecutionModel) mark order.status = FILLED directly
        if fill is not None and not emitted_filled_for_fill:
            ord_obj = self.order_map.get(fill.order_id)
            if ord_obj is not None and self.hooks is not None and self.hooks.has_order_listeners:
                self.hooks.emit_order(
                    OrderEventPayload(
                        run_id=self.run_id,
                        event_type="FILLED",
                        order_id=ord_obj.order_id,
                        symbol=ord_obj.symbol,
                        side=ord_obj.side.name,
                        order_type=ord_obj.order_type.value,
                        status="FILLED",
                        quantity=float(ord_obj.quantity),
                        units=float(ord_obj.units),
                        bar_index=int(fill_bar_index),
                        time=fill.time,
                        origin=ord_obj.origin.value,
                        reason=fill.reason,
                        limit_price=ord_obj.limit_price,
                        stop_price=ord_obj.stop_price,
                        metadata=ord_obj.metadata,
                    )
                )

        if fill is not None:
            if self.hooks is not None and self.hooks.has_fill_listeners:
                self.hooks.emit_fill(
                    FillEventPayload(
                        run_id=self.run_id,
                        fill_id=fill.fill_id,
                        order_id=fill.order_id,
                        symbol=fill.symbol,
                        side=fill.side.name,
                        price=float(fill.price),
                        quantity=float(fill.quantity),
                        units=float(fill.units),
                        fee=float(fill.fee),
                        slippage=float(fill.slippage),
                        bar_index=int(fill_bar_index),
                        time=fill.time,
                        reason=fill.reason,
                        metadata=fill.metadata,
                    )
                )
            if self.logger is not None:
                self.logger.info(
                    "ORDER_FILLED",
                    f"Fill {fill.fill_id} for {fill.order_id}: {fill.side.value} {fill.quantity} {fill.symbol} @ {fill.price:.5f}",
                    run_id=self.run_id,
                    fill_id=fill.fill_id,
                    order_id=fill.order_id,
                    symbol=fill.symbol,
                    side=fill.side.value,
                    price=float(fill.price),
                    quantity=float(fill.quantity),
                    fee=float(fill.fee),
                    bar_index=int(fill_bar_index),
                )

        new_trades = portfolio.closed_trades[self.seen_trades_count :]
        self.seen_trades_count = len(portfolio.closed_trades)
        for tr in new_trades:
            if self.hooks is not None and self.hooks.has_trade_listeners:
                r_mult = tr.get("r_multiple")
                self.hooks.emit_trade(
                    TradeEventPayload(
                        run_id=self.run_id,
                        trade_id=str(tr["trade_id"]),
                        position_id=str(tr["position_id"]),
                        symbol=str(tr["symbol"]),
                        direction=str(tr["direction"]),
                        entry_time=pd.Timestamp(tr["entry_time"]),
                        exit_time=pd.Timestamp(tr["exit_time"]),
                        entry_price=float(tr["entry_price"]),
                        exit_price=float(tr["exit_price"]),
                        quantity=float(tr["quantity"]),
                        units=float(tr["units"]),
                        gross_pnl=float(tr["gross_pnl"]),
                        net_pnl=float(tr["net_pnl"]),
                        total_fee=float(tr["total_fee"]),
                        return_pct=float(tr["return_pct"]),
                        r_multiple=float(r_mult) if r_mult is not None and pd.notna(r_mult) else None,
                        reason=str(tr["reason"]),
                    )
                )
            if self.logger is not None:
                self.logger.info(
                    "TRADE_CLOSED",
                    f"Trade {tr['trade_id']} closed ({tr['direction']} {tr['symbol']}): net_pnl={float(tr['net_pnl']):.4f}",
                    run_id=self.run_id,
                    trade_id=str(tr["trade_id"]),
                    symbol=str(tr["symbol"]),
                    direction=str(tr["direction"]),
                    net_pnl=float(tr["net_pnl"]),
                    gross_pnl=float(tr["gross_pnl"]),
                    reason=str(tr["reason"]),
                )

    def emit_equity_snapshot(
        self,
        bar_index: int,
        time: pd.Timestamp,
        balance: float,
        equity: float,
        portfolio: Portfolio,
    ) -> None:
        if self.hooks is None or not self.hooks.has_equity_listeners:
            return
        if equity > self.peak_equity:
            self.peak_equity = float(equity)
        dd_pct = (
            ((float(equity) - self.peak_equity) / self.peak_equity) * 100.0
            if self.peak_equity > 0.0
            else 0.0
        )
        open_count = 0
        used_margin = 0.0
        for p in portfolio.active_positions.values():
            if not p.is_flat:
                open_count += 1
                used_margin += float(getattr(p, "used_margin", 0.0) or 0.0)
        self.hooks.emit_equity(
            EquityEventPayload(
                run_id=self.run_id,
                bar_index=int(bar_index),
                time=pd.Timestamp(time),
                balance=float(balance),
                equity=float(equity),
                unrealized_pnl=float(equity) - float(balance),
                used_margin=used_margin,
                free_margin=float(equity) - used_margin,
                open_positions=open_count,
                drawdown_pct=dd_pct,
            )
        )


class BacktestEngine:
    """
    Backtest Engine đóng vai trò là Orchestrator:
    - Điều phối luồng dữ liệu (Data Feed -> Strategy -> RiskManager -> ExecutionModel -> Portfolio).
    - Hoàn toàn Strategy-Agnostic: không chứa logic riêng của bất kỳ chiến lược nào.
    - Hỗ trợ Dependency Injection cho ExecutionModel, SpreadModel và RiskManager.
    - Hỗ trợ cả hai chế độ Strategy: VECTORIZED và EVENT_DRIVEN (cùng BOTH).
    """
    def __init__(
        self,
        config: EngineConfig | None = None,
        execution_model: ExecutionModel | str | None = None,
        risk_manager: BaseRiskManager | None = None,
        spread_model: SpreadModel | None = None,
        hooks: BacktestEventHooks | None = None,
        logger: StructuredLogger | None = None,
    ):
        self.config = config if config is not None else EngineConfig()
        self.spread_model = spread_model if spread_model is not None else self._build_spread_model(self.config)
        self.hooks = hooks
        self.logger = logger

        # Tiêm phụ thuộc (Dependency Injection) các Model + kiểm tra biên thực thi J8
        if isinstance(execution_model, str):
            self.execution_model = ExecutionModelRegistry.create(
                execution_model,
                config=self.config,
                spread_model=self.spread_model,
            )
        elif execution_model is not None:
            assert_backtest_execution_only(execution_model)
            self.execution_model = execution_model
        else:
            fee_model = self._build_fee_model(self.config)
            slip_model = self._build_slippage_model(self.config)
            self.execution_model = StandardExecutionModel(
                spread_model=self.spread_model,
                fee_model=fee_model,
                slippage_model=slip_model,
                conflict_policy=self.config.intrabar_conflict_policy,
                limit_penetration=self.config.limit_penetration,
                contract_size=self.config.instrument.contract_size,
            )
        assert_backtest_execution_only(self.execution_model)
        eff_leverage = (
            self.config.risk.leverage
            if self.config.risk.leverage is not None
            else self.config.account.leverage
        )
        if risk_manager is not None:
            self.risk_manager = risk_manager
            if isinstance(self.risk_manager, SimpleRiskManager):
                if self.risk_manager.fee_model is None and hasattr(self.execution_model, "fee_model"):
                    self.risk_manager.fee_model = self.execution_model.fee_model
                    self.risk_manager.estimator.fee_model = self.execution_model.fee_model
                if self.risk_manager.slippage_model is None and hasattr(self.execution_model, "slippage_model"):
                    self.risk_manager.slippage_model = self.execution_model.slippage_model
                    self.risk_manager.estimator.slippage_model = self.execution_model.slippage_model
        else:
            self.risk_manager = SimpleRiskManager(
                config=self.config.risk,
                instrument_config=self.config.instrument,
                account_currency=self.config.account.account_currency,
                default_leverage=eff_leverage,
                fee_model=getattr(self.execution_model, "fee_model", None),
                slippage_model=getattr(self.execution_model, "slippage_model", None),
            )

    @staticmethod
    def _build_spread_model(cfg: EngineConfig) -> SpreadModel:
        if cfg.spread.spread_points is not None and cfg.spread.spread_points > 0.0:
            return FixedSpreadModel.from_points(cfg.spread.spread_points, cfg.instrument.point_size)
        if cfg.spread.spread_price > 0.0:
            return FixedSpreadModel(spread_price=cfg.spread.spread_price)
        return ZeroSpreadModel()

    @staticmethod
    def _build_fee_model(cfg: EngineConfig) -> BaseFeeModel:
        models: list[BaseFeeModel] = []
        if cfg.fee.fee_rate_per_side > 0.0:
            models.append(PercentageFeeModel(cfg.fee.fee_rate_per_side, currency=cfg.account.base_currency))
        if cfg.fee.commission_per_lot > 0.0:
            models.append(
                FixedCommissionModel(
                    amount_per_lot=cfg.fee.commission_per_lot,
                    mode=cfg.fee.commission_mode,
                    contract_size=cfg.instrument.contract_size,
                    currency=cfg.account.base_currency,
                )
            )
        if not models:
            return ZeroFeeModel(currency=cfg.account.base_currency)
        if len(models) == 1:
            return models[0]
        return CompositeFeeModel(models, currency=cfg.account.base_currency)

    @staticmethod
    def _build_slippage_model(cfg: EngineConfig) -> BaseSlippageModel:
        if cfg.slippage.slippage_rate > 0.0:
            return PercentageSlippageModel(cfg.slippage.slippage_rate)
        if cfg.slippage.slippage_price > 0.0:
            return FixedSlippageModel(cfg.slippage.slippage_price)
        return ZeroSlippageModel()

    @staticmethod
    def _compute_causal_atr(df_bars: pd.DataFrame, period: int) -> list[float]:
        """
        Compute Wilder's ATR(period) strictly causally.
        atr[t] depends ONLY on OHLC bars <= t (zero look-ahead).
        Returns NaN for indices < period - 1.
        """
        if df_bars.empty or not {"high", "low", "close"}.issubset(df_bars.columns):
            return [math.nan] * len(df_bars)
        high = pd.to_numeric(df_bars["high"], errors="coerce").astype(float)
        low = pd.to_numeric(df_bars["low"], errors="coerce").astype(float)
        close = pd.to_numeric(df_bars["close"], errors="coerce").astype(float)
        prev_close = close.shift(1)
        tr = pd.concat(
            [
                (high - low).abs(),
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.ewm(alpha=1.0 / float(period), adjust=False, min_periods=int(period)).mean()
        return atr.tolist()

    def _compute_dynamic_atr_sl_tp_pcts(
        self,
        atr_values: list[float] | None,
        ref_bar_index: int,
        entry_price: float,
    ) -> tuple[float, float] | None:
        cfg_risk = self.config.risk
        if not cfg_risk.use_atr_sl_tp or atr_values is None:
            return None
        if ref_bar_index < 0 or ref_bar_index >= len(atr_values):
            return None
        atr_val = atr_values[ref_bar_index]
        if not math.isfinite(atr_val) or atr_val <= 0.0:
            return None
        if not math.isfinite(entry_price) or entry_price <= 0.0:
            return None
        raw_sl_pct = (atr_val * cfg_risk.atr_sl_multiplier) / entry_price
        sl_pct = min(max(raw_sl_pct, cfg_risk.min_sl_pct), cfg_risk.max_sl_pct)
        tp_pct = sl_pct * (cfg_risk.atr_tp_multiplier / cfg_risk.atr_sl_multiplier)
        return sl_pct, tp_pct

    def _resolve_execution_mode(self, strategy: Strategy, run_mode: StrategyMode | None) -> StrategyMode:
        strategy.__class__.validate_mode_contract()
        strat_mode = getattr(strategy, "mode", StrategyMode.VECTORIZED)
        if run_mode is not None:
            if strat_mode != StrategyMode.BOTH and run_mode != strat_mode:
                raise ValueError(
                    f"Strategy '{strategy.name}' có mode={strat_mode.value}, không thể chạy ở run_mode={run_mode.value}."
                )
            return run_mode
        if strat_mode == StrategyMode.EVENT_DRIVEN:
            return StrategyMode.EVENT_DRIVEN
        return StrategyMode.VECTORIZED

    def _emit_bar_signal(
        self,
        exec_mode: StrategyMode,
        strategy: Strategy,
        signal_list: list[Signal] | None,
        bar_idx: int,
        row: pd.Series,
        df_bars: pd.DataFrame,
        symbol: str,
        pos_view,
    ) -> Signal:
        if exec_mode == StrategyMode.VECTORIZED:
            assert signal_list is not None
            return signal_list[bar_idx]

        ctx = StrategyContext(
            time=pd.Timestamp(row["time"]),
            bar_index=bar_idx,
            symbol=symbol,
            position=pos_view,
            data=df_bars,
        )
        emitted = strategy.on_bar(row.copy(), ctx)
        if emitted is None:
            return Signal(time=pd.Timestamp(row["time"]), symbol=symbol, signal_type=SignalType.FLAT)
        if isinstance(emitted, list):
            if not emitted:
                return Signal(time=pd.Timestamp(row["time"]), symbol=symbol, signal_type=SignalType.FLAT)
            sig = emitted[0]
        else:
            sig = emitted
        if not isinstance(sig, Signal):
            raise TypeError(f"on_bar() phải trả về Signal | list[Signal] | None, nhận {type(sig).__name__}.")
        if sig.symbol != symbol:
            raise ValueError(f"Signal.symbol ({sig.symbol}) không khớp với cfg.instrument.symbol ({symbol}).")
        return sig

    @staticmethod
    def _call_approve(
        risk_manager: BaseRiskManager,
        intent: OrderIntent,
        balance: float,
        equity: float,
        ref_price: float | None,
        context: RiskContext | None = None,
    ) -> OrderIntent | None:
        try:
            return risk_manager.approve_order_intent(
                intent, balance, equity, reference_price=ref_price, context=context
            )
        except TypeError:
            try:
                return risk_manager.approve_order_intent(
                    intent, balance, equity, reference_price=ref_price
                )
            except TypeError:
                return risk_manager.approve_order_intent(intent, balance, equity)

    @staticmethod
    def _finalize_sl_tp(
        risk_manager: BaseRiskManager,
        order: Order,
        proposed_fill_price: float,
        context: RiskContext | None = None,
    ) -> tuple[bool, str, float | None, float | None]:
        if hasattr(risk_manager, "finalize_entry_sl_tp"):
            try:
                return risk_manager.finalize_entry_sl_tp(
                    order, proposed_fill_price, context=context
                )
            except TypeError:
                return risk_manager.finalize_entry_sl_tp(order, proposed_fill_price)
        sl_p = order.stop_loss_price
        tp_p = order.take_profit_price
        if sl_p is None and order.stop_loss_pct:
            sl_p = proposed_fill_price * (1.0 - order.stop_loss_pct) if order.side == OrderSide.BUY else proposed_fill_price * (1.0 + order.stop_loss_pct)
        if tp_p is None and order.take_profit_pct:
            tp_p = proposed_fill_price * (1.0 + order.take_profit_pct) if order.side == OrderSide.BUY else proposed_fill_price * (1.0 - order.take_profit_pct)
        return True, "OK", sl_p, tp_p

    def _build_risk_context(
        self,
        bar_time: pd.Timestamp,
        bar_index: int,
        account: Account,
        current_equity: float,
        portfolio: Portfolio,
        order_manager: OrderManager,
        quote_bar: QuoteBar | None = None,
        ref_price: float | None = None,
    ) -> RiskContext:
        symbol = self.config.instrument.symbol
        mark_prices: dict[str, float] = {}
        for sym, pos in portfolio.active_positions.items():
            if not pos.is_flat:
                if quote_bar is not None and sym == symbol:
                    mark_prices[sym] = quote_bar.bid_close if pos.is_long else quote_bar.ask_close
                else:
                    mark_prices[sym] = float(pos.avg_entry_price)
        if quote_bar is not None and symbol not in mark_prices:
            mark_prices[symbol] = quote_bar.mid_close

        pending_entries = [
            o
            for o in order_manager.orders
            if o.status == OrderStatus.PENDING and o.origin == OrderOrigin.STRATEGY_ENTRY
        ]
        return RiskContext(
            timestamp=bar_time,
            bar_index=bar_index,
            current_balance=account.balance,
            current_equity=current_equity,
            net_deposits=account.net_deposits,
            reference_price=ref_price,
            quote_bar=quote_bar,
            active_positions=portfolio.active_positions,
            pending_entry_orders=pending_entries,
            mark_prices=mark_prices,
            instrument_by_symbol=portfolio.instrument_by_symbol,
            account_currency=account.account_currency,
        )

    @staticmethod
    def _call_intrabar_exit(
        risk_manager: BaseRiskManager,
        symbol: str,
        side: OrderSide,
        entry_price: float,
        units: float,
        bar: pd.Series,
        active_directives: dict[str, Any],
    ) -> OrderIntent | None:
        try:
            return risk_manager.check_intrabar_exit(
                symbol=symbol,
                side=side,
                entry_price=entry_price,
                units=units,
                bar=bar,
                stop_loss_price=active_directives.get("stop_loss_price"),
                take_profit_price=active_directives.get("take_profit_price"),
                stop_loss_pct=active_directives.get("stop_loss_pct"),
                take_profit_pct=active_directives.get("take_profit_pct"),
            )
        except TypeError:
            return risk_manager.check_intrabar_exit(
                symbol=symbol,
                side=side,
                entry_price=entry_price,
                units=units,
                bar=bar,
            )

    def _submit_intent(
        self,
        intent: OrderIntent,
        bar_time: pd.Timestamp,
        bar_index: int,
        eligible_from_bar: int,
        default_ref_price: float,
        pos_units: float,
        account_balance: float,
        current_equity: float,
        order_manager: OrderManager,
        strategy: Strategy,
        portfolio: Portfolio | None = None,
        account: Account | None = None,
        quote_bar: QuoteBar | None = None,
        atr_values: list[float] | None = None,
        dynamic_atr_sl_orders: set[str] | None = None,
        dynamic_atr_tp_orders: set[str] | None = None,
    ) -> Order | None:
        cfg = self.config
        if intent.origin == OrderOrigin.STRATEGY_EXIT or intent.reason == "STRATEGY_EXIT":
            explicit_qty = bool(intent.metadata.get("explicit_exit_quantity")) if intent.metadata else False
            if explicit_qty and intent.quantity is not None and intent.quantity > 0:
                qty_lots = float(intent.quantity)
                exit_units = min(cfg.instrument.lots_to_units(qty_lots), pos_units)
                qty_lots = (
                    exit_units / cfg.instrument.contract_size
                    if cfg.instrument.contract_size > 0
                    else qty_lots
                )
            else:
                exit_units = pos_units
                qty_lots = (
                    pos_units / cfg.instrument.contract_size
                    if cfg.instrument.contract_size > 0
                    else cfg.instrument.lot_size
                )
            exit_intent = OrderIntent(
                symbol=intent.symbol,
                side=intent.side,
                order_type=OrderType.MARKET,
                quantity=qty_lots,
                origin=OrderOrigin.STRATEGY_EXIT,
                reason="STRATEGY_EXIT",
                metadata=dict(intent.metadata) if intent.metadata else {},
            )
            return order_manager.create_from_intent(
                exit_intent,
                time=bar_time,
                units=exit_units,
                bar_index=bar_index,
                eligible_from_bar=eligible_from_bar,
            )

        if intent.order_type == OrderType.LIMIT and intent.limit_price is not None:
            ref_price = intent.limit_price
        elif intent.order_type == OrderType.STOP_MARKET and intent.stop_price is not None:
            ref_price = intent.stop_price
        else:
            ref_price = default_ref_price

        needs_dynamic_sl = (
            cfg.risk.use_atr_sl_tp
            and intent.stop_loss_price is None
            and intent.stop_loss_pct is None
        )
        needs_dynamic_tp = (
            cfg.risk.use_atr_sl_tp
            and intent.take_profit_price is None
            and intent.take_profit_pct is None
        )
        if needs_dynamic_sl or needs_dynamic_tp:
            pre_atr_idx = bar_index if eligible_from_bar > bar_index else (bar_index - 1)
            dyn_pcts = self._compute_dynamic_atr_sl_tp_pcts(atr_values, pre_atr_idx, ref_price)
            if dyn_pcts is not None:
                dyn_sl_pct, dyn_tp_pct = dyn_pcts
                intent = replace(
                    intent,
                    stop_loss_pct=dyn_sl_pct if needs_dynamic_sl else intent.stop_loss_pct,
                    take_profit_pct=dyn_tp_pct if needs_dynamic_tp else intent.take_profit_pct,
                )

        risk_ctx: RiskContext | None = None
        if portfolio is not None and account is not None:
            risk_ctx = self._build_risk_context(
                bar_time=bar_time,
                bar_index=bar_index,
                account=account,
                current_equity=current_equity,
                portfolio=portfolio,
                order_manager=order_manager,
                quote_bar=quote_bar,
                ref_price=ref_price,
            )

        approved_intent = self._call_approve(
            self.risk_manager, intent, account_balance, current_equity, ref_price, context=risk_ctx
        )
        if approved_intent is not None:
            qty_lots = approved_intent.quantity if approved_intent.quantity is not None else cfg.instrument.lot_size
            order_units = cfg.instrument.lots_to_units(qty_lots)
            created_order = order_manager.create_from_intent(
                approved_intent,
                time=bar_time,
                units=order_units,
                bar_index=bar_index,
                eligible_from_bar=eligible_from_bar,
            )
            if created_order is not None:
                if needs_dynamic_sl and dynamic_atr_sl_orders is not None:
                    dynamic_atr_sl_orders.add(created_order.order_id)
                if needs_dynamic_tp and dynamic_atr_tp_orders is not None:
                    dynamic_atr_tp_orders.add(created_order.order_id)
            return created_order

        reject_reason = getattr(self.risk_manager, "last_reject_reason", None) or "RISK_REJECTED"
        raw_qty = intent.quantity if isinstance(intent.quantity, (int, float)) and intent.quantity > 0 else cfg.instrument.lot_size
        raw_units = cfg.instrument.lots_to_units(raw_qty)
        order_manager.create_rejected_order(
            time=bar_time,
            symbol=intent.symbol,
            side=intent.side,
            order_type=intent.order_type,
            quantity=float(raw_qty),
            units=float(raw_units),
            limit_price=intent.limit_price,
            stop_price=intent.stop_price,
            bar_index=bar_index,
            reject_reason=reject_reason,
            origin=OrderOrigin.STRATEGY_ENTRY,
        )
        if hasattr(strategy, "on_intent_rejected"):
            strategy.on_intent_rejected(intent, reject_reason)
        return None

    def run(
        self,
        market_data: pd.DataFrame | MarketData,
        strategy: Strategy,
        trade_start: int = 0,
        run_mode: StrategyMode | None = None,
        benchmark_data: pd.DataFrame | pd.Series | None = None,
        *,
        hooks: BacktestEventHooks | None = None,
        logger: StructuredLogger | None = None,
        run_id: str | None = None,
        data_version: str | None = None,
        data_source: str | None = None,
    ) -> BacktestResult:
        if isinstance(market_data, MarketData):
            raw_market_df = market_data.data
            eff_data_version = data_version or market_data.data_version
            eff_data_source = data_source or market_data.source
            eff_data_fp = market_data.data_fingerprint
        else:
            raw_market_df = market_data
            eff_data_version = data_version or "1.0.0"
            eff_data_source = data_source or "dataframe"
            eff_data_fp = compute_data_fingerprint(raw_market_df)

        version_info = build_version_info(
            strategy=strategy,
            market_data_df=raw_market_df,
            data_version=eff_data_version,
            data_source=eff_data_source,
            data_fingerprint=eff_data_fp,
        )

        eff_hooks = hooks if hooks is not None else self.hooks
        eff_logger = logger if logger is not None else self.logger
        if eff_hooks is not None and eff_hooks.logger is None and eff_logger is not None:
            eff_hooks.logger = eff_logger
        eff_run_id = (
            run_id
            or (eff_logger.run_id if eff_logger is not None and eff_logger.run_id else None)
            or f"RUN-{uuid.uuid4().hex[:12]}"
        )
        tracker = (
            _RuntimeEventTracker(
                run_id=eff_run_id,
                initial_balance=self.config.account.initial_balance,
                hooks=eff_hooks,
                logger=eff_logger,
            )
            if ((eff_hooks is not None and eff_hooks.has_listeners) or eff_logger is not None)
            else None
        )

        if hasattr(strategy, "reset"):
            strategy.reset()
        if hasattr(self.risk_manager, "reset_for_run"):
            self.risk_manager.reset_for_run()
        if hasattr(self.execution_model, "reset_for_run"):
            self.execution_model.reset_for_run()

        cfg = self.config
        symbol = cfg.instrument.symbol
        exec_mode = self._resolve_execution_mode(strategy, run_mode)

        if exec_mode == StrategyMode.VECTORIZED:
            raw_output = strategy.generate_signals(raw_market_df.copy())
            df_bars = (raw_output.data if hasattr(raw_output, "data") else raw_output).reset_index(drop=True)
            signal_list: list[Signal] | None = frame_to_signals(raw_output, symbol=symbol)
        else:
            required_ohlc = {"time", "open", "high", "low", "close"}
            missing = required_ohlc.difference(raw_market_df.columns)
            if missing:
                raise ValueError(f"Dữ liệu đầu vào thiếu cột OHLC bắt buộc: {sorted(missing)}")
            df_bars = raw_market_df.copy().reset_index(drop=True)
            signal_list = None

        warmup = getattr(strategy, "warmup_period", 0)
        if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
            raise ValueError("warmup_period phải là số nguyên không âm.")
        if len(df_bars) < warmup:
            raise ValueError(f"Không đủ dữ liệu ({len(df_bars)} nến) cho warmup_period ({warmup}).")
        if not 0 <= trade_start < len(df_bars):
            raise ValueError("trade_start nằm ngoài phạm vi dữ liệu.")
        effective_trade_start = max(trade_start, warmup)

        if eff_logger is not None:
            eff_logger.info(
                "RUN_START",
                f"Starting backtest for strategy '{strategy.name}' on {symbol} ({len(df_bars)} bars)",
                run_id=eff_run_id,
                strategy=strategy.name,
                strategy_version=version_info.strategy_version,
                symbol=symbol,
                mode=exec_mode.value,
                bars=len(df_bars),
                effective_trade_start=effective_trade_start,
                engine_version=version_info.engine_version,
            )

        if not isinstance(self.execution_model, StandardExecutionModel):
            return self._run_custom_execution_model(
                df_bars=df_bars,
                strategy=strategy,
                exec_mode=exec_mode,
                signal_list=signal_list,
                warmup=warmup,
                effective_trade_start=effective_trade_start,
                benchmark_data=benchmark_data,
                tracker=tracker,
                version_info=version_info,
                eff_logger=eff_logger,
                eff_run_id=eff_run_id,
            )

        # ---------------------------------------------------------------------
        # STANDARD 3-PHASE BAR EXECUTION PIPELINE (GROUP D V1.0)
        # ---------------------------------------------------------------------
        exec_model: StandardExecutionModel = self.execution_model
        spread_model = exec_model.spread_model if hasattr(exec_model, "spread_model") else self.spread_model
        quote_df = spread_model.to_quote_frame(df_bars, price_type=cfg.spread.price_type, symbol=symbol)
        quote_bars = [QuoteBar.from_series(quote_df.iloc[idx], symbol=symbol) for idx in range(len(quote_df))]

        account = Account(
            initial_balance=cfg.account.initial_balance,
            base_currency=cfg.account.base_currency,
            account_currency=cfg.account.account_currency,
        )
        account.validate_currency_compatibility(cfg.instrument.quote_currency)
        eff_leverage = (
            cfg.risk.leverage if cfg.risk.leverage is not None else cfg.account.leverage
        )
        portfolio = Portfolio(
            account=account,
            instrument_config=cfg.instrument,
            default_position_mode=cfg.default_position_mode,
            position_mode_by_symbol=cfg.position_mode_by_symbol,
            default_leverage=eff_leverage,
        )
        order_manager = OrderManager()
        translator = SignalTranslator(
            default_quantity=cfg.instrument.lot_size,
            reverse_policy=cfg.reverse_policy,
            position_mode=cfg.default_position_mode,
            position_mode_by_symbol=cfg.position_mode_by_symbol,
        )

        pending_exit_order: Order | None = None
        equity_rows: list[dict[str, Any]] = []
        atr_values: list[float] | None = (
            self._compute_causal_atr(df_bars, cfg.risk.atr_period)
            if cfg.risk.use_atr_sl_tp
            else None
        )
        dynamic_atr_sl_orders: set[str] = set()
        dynamic_atr_tp_orders: set[str] = set()

        def _commit(prop, b_idx: int, **kw):
            fill_obj = exec_model.commit_proposal(prop, order_manager, portfolio, **kw)
            if tracker is not None:
                tracker.sync_orders_and_trades(
                    order_manager, portfolio, fill=fill_obj, fill_bar_index=b_idx
                )
            return fill_obj

        for i, row in df_bars.iterrows():
            quote_bar = quote_bars[i]
            bar_time = quote_bar.time
            pos = portfolio.get_position(symbol)

            if i < effective_trade_start:
                equity_rows.append({
                    "time": row.time,
                    "balance": account.balance,
                    "equity": account.balance,
                    "position": 0,
                })
                if tracker is not None:
                    tracker.emit_equity_snapshot(i, bar_time, account.balance, account.balance, portfolio)
                if i == effective_trade_start - 1 and i >= warmup - 1 and i + 1 < len(df_bars):
                    if hasattr(self.risk_manager, "update_portfolio_state"):
                        ctx_pre = self._build_risk_context(
                            bar_time=bar_time,
                            bar_index=i,
                            account=account,
                            current_equity=account.balance,
                            portfolio=portfolio,
                            order_manager=order_manager,
                            quote_bar=quote_bar,
                        )
                        self.risk_manager.update_portfolio_state(ctx_pre)
                    sig = self._emit_bar_signal(exec_mode, strategy, signal_list, i, row, df_bars, symbol, pos.to_view())
                    intent = translator.translate(sig, pos.to_view())
                    if intent is not None:
                        ref_close = quote_bar.ask_close if intent.side == OrderSide.BUY else quote_bar.bid_close
                        created = self._submit_intent(
                            intent=intent,
                            bar_time=bar_time,
                            bar_index=i,
                            eligible_from_bar=i + 1,
                            default_ref_price=ref_close,
                            pos_units=pos.units,
                            account_balance=account.balance,
                            current_equity=account.balance,
                            order_manager=order_manager,
                            strategy=strategy,
                            portfolio=portfolio,
                            account=account,
                            quote_bar=quote_bar,
                            atr_values=atr_values,
                            dynamic_atr_sl_orders=dynamic_atr_sl_orders,
                            dynamic_atr_tp_orders=dynamic_atr_tp_orders,
                        )
                        if created is not None and created.origin == OrderOrigin.STRATEGY_EXIT:
                            pending_exit_order = created
                        if tracker is not None:
                            tracker.sync_orders_and_trades(order_manager, portfolio)
                continue

            # =================================================================
            # PHASE 1: OPEN PROCESSING
            # =================================================================
            # 1.1 Protective SL/TP Gap at Open (for positions opened on prior bars)
            if not pos.is_flat:
                gap_prop = exec_model.propose_protective_open(pos, quote_bar, bar_index=i)
                if gap_prop is not None:
                    fill = _commit(gap_prop, i)
                    pos = portfolio.get_position(symbol)
                    if hasattr(strategy, "on_fill"):
                        strategy.on_fill(FillView.from_fill(fill))
                    # Cancel stale pending strategy exit order if position was just closed by Gap SL/TP
                    if pending_exit_order is not None and pending_exit_order.status == OrderStatus.PENDING:
                        order_manager.cancel_order(
                            pending_exit_order,
                            timestamp=bar_time,
                            bar_index=i,
                            reason="POSITION_ALREADY_CLOSED",
                        )
                        pending_exit_order = None

            # 1.2 Pending STRATEGY_EXIT Order at Open
            if pending_exit_order is not None:
                if pending_exit_order.status == OrderStatus.PENDING:
                    if pos.is_flat:
                        order_manager.cancel_order(
                            pending_exit_order,
                            timestamp=bar_time,
                            bar_index=i,
                            reason="POSITION_ALREADY_CLOSED",
                        )
                    else:
                        exit_prop = exec_model.propose_entry_open(pending_exit_order, quote_bar, bar_index=i)
                        if exit_prop is not None:
                            fill = _commit(exit_prop, i)
                            pos = portfolio.get_position(symbol)
                            if hasattr(strategy, "on_fill"):
                                strategy.on_fill(FillView.from_fill(fill))
                            # If REVERSE policy attached reverse_signal, create the opposite entry order now
                            rev_sig = pending_exit_order.metadata.get("reverse_signal") if pending_exit_order.metadata else None
                            if pos.is_flat and rev_sig is not None:
                                rev_intent = translator.translate(rev_sig, pos.to_view())
                                if rev_intent is not None:
                                    ref_open = quote_bar.ask_open if rev_intent.side == OrderSide.BUY else quote_bar.bid_open
                                    self._submit_intent(
                                        intent=rev_intent,
                                        bar_time=bar_time,
                                        bar_index=i,
                                        eligible_from_bar=i,
                                        default_ref_price=ref_open,
                                        pos_units=pos.units,
                                        account_balance=account.balance,
                                        current_equity=account.balance,
                                        order_manager=order_manager,
                                        strategy=strategy,
                                        portfolio=portfolio,
                                        account=account,
                                        quote_bar=quote_bar,
                                        atr_values=atr_values,
                                        dynamic_atr_sl_orders=dynamic_atr_sl_orders,
                                        dynamic_atr_tp_orders=dynamic_atr_tp_orders,
                                    )
                pending_exit_order = None
                if tracker is not None:
                    tracker.sync_orders_and_trades(order_manager, portfolio)

            # 1.3 Pending STRATEGY_ENTRY Order at Open (Market, Marketable Limit, or Gapped Stop)
            entry_order = order_manager.get_pending_entry_order(symbol)
            can_enter_open = pos.is_flat or (
                portfolio.get_position_mode(symbol) == PositionMode.NETTING_SCALE_IN
                and entry_order is not None
                and ((pos.is_long and entry_order.side == OrderSide.BUY) or (pos.is_short and entry_order.side == OrderSide.SELL))
            )
            if can_enter_open and entry_order is not None:
                entry_open_prop = exec_model.propose_entry_open(entry_order, quote_bar, bar_index=i)
                if entry_open_prop is not None:
                    ctx_open = self._build_risk_context(
                        bar_time=bar_time,
                        bar_index=i,
                        account=account,
                        current_equity=portfolio.get_equity({symbol: quote_bar}),
                        portfolio=portfolio,
                        order_manager=order_manager,
                        quote_bar=quote_bar,
                        ref_price=entry_open_prop.fill_price,
                    )
                    if cfg.risk.use_atr_sl_tp and atr_values is not None:
                        dyn_pcts = self._compute_dynamic_atr_sl_tp_pcts(
                            atr_values, i - 1, entry_open_prop.fill_price
                        )
                        if dyn_pcts is not None:
                            dyn_sl_pct, dyn_tp_pct = dyn_pcts
                            if entry_order.order_id in dynamic_atr_sl_orders:
                                entry_order.stop_loss_pct = dyn_sl_pct
                            if entry_order.order_id in dynamic_atr_tp_orders:
                                entry_order.take_profit_pct = dyn_tp_pct
                    ok, reason, sl_p, tp_p = self._finalize_sl_tp(
                        self.risk_manager, entry_order, entry_open_prop.fill_price, context=ctx_open
                    )
                    if ok:
                        fill = _commit(
                            entry_open_prop,
                            i,
                            stop_loss_price=sl_p,
                            take_profit_price=tp_p,
                        )
                        pos = portfolio.get_position(symbol)
                        if hasattr(strategy, "on_fill"):
                            strategy.on_fill(FillView.from_fill(fill))
                    else:
                        order_manager.reject_pending_order(
                            entry_order, timestamp=bar_time, bar_index=i, reason=reason
                        )
                        if hasattr(strategy, "on_intent_rejected"):
                            strategy.on_intent_rejected(entry_order, reason)
            if tracker is not None:
                tracker.sync_orders_and_trades(order_manager, portfolio)

            # =================================================================
            # PHASE 2: RANGE PROCESSING
            # =================================================================
            # 2.1 Protective SL/TP in Range (for positions open prior to Range)
            if not pos.is_flat:
                range_exit_prop = exec_model.propose_protective_range(pos, quote_bar, bar_index=i)
                if range_exit_prop is not None:
                    fill = _commit(range_exit_prop, i)
                    pos = portfolio.get_position(symbol)
                    if hasattr(strategy, "on_fill"):
                        strategy.on_fill(FillView.from_fill(fill))

            # 2.2 Pending LIMIT / STOP_MARKET Entry in Range (when flat or scale-in allowed)
            # Positions opened here get opened_phase=RANGE and are NOT evaluated for SL/TP in this same bar!
            entry_order = order_manager.get_pending_entry_order(symbol)
            can_enter_range = pos.is_flat or (
                portfolio.get_position_mode(symbol) == PositionMode.NETTING_SCALE_IN
                and entry_order is not None
                and ((pos.is_long and entry_order.side == OrderSide.BUY) or (pos.is_short and entry_order.side == OrderSide.SELL))
            )
            if can_enter_range and entry_order is not None:
                range_entry_prop = exec_model.propose_entry_range(entry_order, quote_bar, bar_index=i)
                if range_entry_prop is not None:
                    ctx_range = self._build_risk_context(
                        bar_time=bar_time,
                        bar_index=i,
                        account=account,
                        current_equity=portfolio.get_equity({symbol: quote_bar}),
                        portfolio=portfolio,
                        order_manager=order_manager,
                        quote_bar=quote_bar,
                        ref_price=range_entry_prop.fill_price,
                    )
                    if cfg.risk.use_atr_sl_tp and atr_values is not None:
                        dyn_pcts = self._compute_dynamic_atr_sl_tp_pcts(
                            atr_values, i - 1, range_entry_prop.fill_price
                        )
                        if dyn_pcts is not None:
                            dyn_sl_pct, dyn_tp_pct = dyn_pcts
                            if entry_order.order_id in dynamic_atr_sl_orders:
                                entry_order.stop_loss_pct = dyn_sl_pct
                            if entry_order.order_id in dynamic_atr_tp_orders:
                                entry_order.take_profit_pct = dyn_tp_pct
                    ok, reason, sl_p, tp_p = self._finalize_sl_tp(
                        self.risk_manager, entry_order, range_entry_prop.fill_price, context=ctx_range
                    )
                    if ok:
                        fill = _commit(
                            range_entry_prop,
                            i,
                            stop_loss_price=sl_p,
                            take_profit_price=tp_p,
                        )
                        pos = portfolio.get_position(symbol)
                        if hasattr(strategy, "on_fill"):
                            strategy.on_fill(FillView.from_fill(fill))
                    else:
                        order_manager.reject_pending_order(
                            entry_order, timestamp=bar_time, bar_index=i, reason=reason
                        )
                        if hasattr(strategy, "on_intent_rejected"):
                            strategy.on_intent_rejected(entry_order, reason)
            if tracker is not None:
                tracker.sync_orders_and_trades(order_manager, portfolio)

            # =================================================================
            # PHASE 3: CLOSE PROCESSING & MARK-TO-MARKET
            # =================================================================
            # 3.1 Check Order Expirations after Bar i
            next_bar_time = quote_bars[i + 1].time if i + 1 < len(quote_bars) else None
            order_manager.check_expirations_after_bar(
                bar_index=i, timestamp=bar_time, next_timestamp=next_bar_time
            )

            # 3.1b Time Barrier (max_holding_bars) at Bar Close (after intrabar SL/TP check)
            pos = portfolio.get_position(symbol)
            if (
                cfg.risk.max_holding_bars is not None
                and not pos.is_flat
                and pos.opened_bar_index is not None
                and (i - pos.opened_bar_index) >= cfg.risk.max_holding_bars
            ):
                tb_prop = exec_model.propose_forced_liquidation(
                    pos,
                    quote_bar,
                    bar_index=i,
                    phase=ExecutionPhase.CLOSE,
                    reason="TIME_BARRIER",
                )
                if tb_prop is not None:
                    tb_fill = _commit(tb_prop, i)
                    pos = portfolio.get_position(symbol)
                    if hasattr(strategy, "on_fill"):
                        strategy.on_fill(FillView.from_fill(tb_fill))
                    if (
                        pending_exit_order is not None
                        and pending_exit_order.status == OrderStatus.PENDING
                        and pos.is_flat
                    ):
                        order_manager.cancel_order(
                            pending_exit_order,
                            timestamp=bar_time,
                            bar_index=i,
                            reason="POSITION_ALREADY_CLOSED",
                        )
                        pending_exit_order = None

            # 3.2 Mark-to-Market Equity & Risk State Update at Bar Close
            pos = portfolio.get_position(symbol)
            current_equity = portfolio.get_equity({symbol: quote_bar})

            if hasattr(self.risk_manager, "update_portfolio_state"):
                ctx_close = self._build_risk_context(
                    bar_time=bar_time,
                    bar_index=i,
                    account=account,
                    current_equity=current_equity,
                    portfolio=portfolio,
                    order_manager=order_manager,
                    quote_bar=quote_bar,
                )
                margin_snap = self.risk_manager.update_portfolio_state(ctx_close)

                # 3.2a Margin Stop-Out Forced Liquidation
                if margin_snap.is_stop_out and not pos.is_flat:
                    if hasattr(self.risk_manager, "audit_log"):
                        self.risk_manager.audit_log.record_event(
                            event_type="MARGIN_STOP_OUT",
                            timestamp=bar_time,
                            symbol=symbol,
                            reject_code="MARGIN_STOP_OUT",
                            details=(
                                f"margin_level_pct={margin_snap.margin_level_pct:.2f}% <= "
                                f"stop_out={cfg.risk.stop_out_level_pct}%"
                            ),
                        )
                    stop_out_positions = self.risk_manager.margin_model.select_positions_for_stop_out(
                        active_positions=portfolio.active_positions,
                        mark_prices=ctx_close.mark_prices,
                        instrument_by_symbol=portfolio.instrument_by_symbol,
                        default_instrument=cfg.instrument,
                        account_currency=account.account_currency,
                    )
                    for so_pos in stop_out_positions:
                        if so_pos.is_flat:
                            continue
                        so_prop = exec_model.propose_forced_liquidation(
                            so_pos,
                            quote_bar,
                            bar_index=i,
                            phase=ExecutionPhase.CLOSE,
                            reason="MARGIN_STOP_OUT",
                        )
                        if so_prop is not None:
                            so_fill = _commit(so_prop, i)
                            if hasattr(strategy, "on_fill"):
                                strategy.on_fill(FillView.from_fill(so_fill))
                        current_equity = portfolio.get_equity({symbol: quote_bar})
                        ctx_recheck = self._build_risk_context(
                            bar_time=bar_time,
                            bar_index=i,
                            account=account,
                            current_equity=current_equity,
                            portfolio=portfolio,
                            order_manager=order_manager,
                            quote_bar=quote_bar,
                        )
                        margin_snap = self.risk_manager.update_portfolio_state(ctx_recheck)
                        if not margin_snap.is_stop_out:
                            break
                    pos = portfolio.get_position(symbol)
                    if pending_exit_order is not None and pending_exit_order.status == OrderStatus.PENDING and pos.is_flat:
                        order_manager.cancel_order(
                            pending_exit_order,
                            timestamp=bar_time,
                            bar_index=i,
                            reason="POSITION_ALREADY_CLOSED",
                        )
                        pending_exit_order = None

                # 3.2b Max Drawdown Forced Liquidation (when liquidate_on_max_drawdown=True)
                if (
                    hasattr(self.risk_manager, "drawdown_monitor")
                    and self.risk_manager.drawdown_monitor.consume_liquidation_request()
                ):
                    for dd_pos in list(portfolio.active_positions.values()):
                        if dd_pos.is_flat:
                            continue
                        dd_prop = exec_model.propose_forced_liquidation(
                            dd_pos,
                            quote_bar,
                            bar_index=i,
                            phase=ExecutionPhase.CLOSE,
                            reason="MAX_DRAWDOWN_LIQUIDATION",
                        )
                        if dd_prop is not None:
                            dd_fill = _commit(dd_prop, i)
                            if hasattr(strategy, "on_fill"):
                                strategy.on_fill(FillView.from_fill(dd_fill))
                    pos = portfolio.get_position(symbol)
                    current_equity = portfolio.get_equity({symbol: quote_bar})
                    if pending_exit_order is not None and pending_exit_order.status == OrderStatus.PENDING and pos.is_flat:
                        order_manager.cancel_order(
                            pending_exit_order,
                            timestamp=bar_time,
                            bar_index=i,
                            reason="POSITION_ALREADY_CLOSED",
                        )
                        pending_exit_order = None

            position_code = 1 if pos.is_long else (-1 if pos.is_short else 0)
            equity_rows.append({
                "time": row.time,
                "balance": account.balance,
                "equity": current_equity,
                "position": position_code,
            })
            if tracker is not None:
                tracker.sync_orders_and_trades(order_manager, portfolio)
                tracker.emit_equity_snapshot(i, bar_time, account.balance, current_equity, portfolio)

            # 3.3 Emit Strategy Signal at Bar Close -> Create Pending Order eligible from Bar i + 1
            if i + 1 < len(df_bars) and i >= warmup - 1:
                sig = self._emit_bar_signal(exec_mode, strategy, signal_list, i, row, df_bars, symbol, pos.to_view())
                intent = translator.translate(sig, pos.to_view())
                if intent is not None:
                    ref_close = quote_bar.ask_close if intent.side == OrderSide.BUY else quote_bar.bid_close
                    created = self._submit_intent(
                        intent=intent,
                        bar_time=bar_time,
                        bar_index=i,
                        eligible_from_bar=i + 1,
                        default_ref_price=ref_close,
                        pos_units=pos.units,
                        account_balance=account.balance,
                        current_equity=current_equity,
                        order_manager=order_manager,
                        strategy=strategy,
                        portfolio=portfolio,
                        account=account,
                        quote_bar=quote_bar,
                        atr_values=atr_values,
                        dynamic_atr_sl_orders=dynamic_atr_sl_orders,
                        dynamic_atr_tp_orders=dynamic_atr_tp_orders,
                    )
                    if created is not None and created.origin == OrderOrigin.STRATEGY_EXIT:
                        pending_exit_order = created
                    if tracker is not None:
                        tracker.sync_orders_and_trades(order_manager, portfolio)

        # =====================================================================
        # END OF TEST: EXPIRE PENDING ORDERS & FORCE CLOSE OPEN POSITION
        # =====================================================================
        pos = portfolio.get_position(symbol)
        if len(quote_bars) > 0:
            last_idx = len(quote_bars) - 1
            last_quote = quote_bars[last_idx]
            order_manager.expire_all_pending(
                timestamp=last_quote.time, bar_index=last_idx, reason="END_OF_TEST"
            )
            if tracker is not None:
                tracker.sync_orders_and_trades(order_manager, portfolio)
            if not pos.is_flat and cfg.force_close_at_end:
                eot_prop = exec_model.propose_end_of_test_close(pos, last_quote, bar_index=last_idx)
                if eot_prop is not None:
                    fill = _commit(eot_prop, last_idx)
                    pos = portfolio.get_position(symbol)
                    if hasattr(strategy, "on_fill"):
                        strategy.on_fill(FillView.from_fill(fill))
                equity_rows[-1].update(balance=account.balance, equity=account.balance, position=0)

        equity_df = pd.DataFrame(equity_rows)
        trades_df = portfolio.trades_to_dataframe()
        orders_df = order_manager.to_dataframe()
        events_df = order_manager.events_to_dataframe()
        ledger_df = account.ledger.to_dataframe()
        open_positions_df = (
            portfolio.open_positions_to_dataframe({symbol: quote_bars[-1]})
            if len(quote_bars) > 0
            else portfolio.open_positions_to_dataframe()
        )
        allocations_df = portfolio.trade_allocations_to_dataframe()
        risk_events_df = (
            self.risk_manager.audit_log.to_dataframe()
            if hasattr(self.risk_manager, "audit_log")
            else pd.DataFrame()
        )

        eff_bench = benchmark_data
        if (
            eff_bench is None
            and cfg.analytics.enable_buy_and_hold_benchmark
            and not df_bars.empty
            and "close" in df_bars.columns
        ):
            eff_bench = build_buy_and_hold_benchmark(
                df_bars,
                initial_balance=cfg.account.initial_balance,
                effective_trade_start=effective_trade_start,
                price_col="close",
            )

        analytics_res = build_analytics_result(
            {
                "equity": equity_df,
                "trades": trades_df,
                "ledger": ledger_df,
                "open_positions": open_positions_df,
                "final_balance": account.balance,
                "config": cfg,
            },
            cfg,
            benchmark_data=eff_bench,
        )

        result_obj = BacktestResult(
            equity=equity_df,
            trades=trades_df,
            orders=orders_df,
            metrics=analytics_res.metrics,
            config=cfg,
            strategy_name=strategy.name,
            strategy_parameters=strategy.get_parameters(),
            signal_log=translator.signal_log,
            effective_trade_start=effective_trade_start,
            order_events=events_df,
            ledger=ledger_df,
            open_positions=open_positions_df,
            trade_allocations=allocations_df,
            risk_events=risk_events_df,
            returns_series=analytics_res.returns_series,
            drawdown_series=analytics_res.drawdown_series,
            drawdown_episodes=analytics_res.drawdown_episodes,
            period_stats=analytics_res.monthly_stats,
            monthly_return_matrix=analytics_res.monthly_return_matrix,
            benchmark_equity=analytics_res.benchmark_series,
            accounting_reconciliation=analytics_res.reconciliation,
            version_info=version_info,
        )
        if eff_logger is not None:
            eff_logger.info(
                "RUN_COMPLETE",
                f"Completed backtest for '{strategy.name}': final_balance={result_obj.final_balance:.4f}, trades={len(trades_df)}",
                run_id=eff_run_id,
                strategy=strategy.name,
                final_balance=result_obj.final_balance,
                final_equity=result_obj.final_equity,
                total_trades=len(trades_df),
                total_orders=len(orders_df),
            )
        return result_obj

    def _run_custom_execution_model(
        self,
        df_bars: pd.DataFrame,
        strategy: Strategy,
        exec_mode: StrategyMode,
        signal_list: list[Signal] | None,
        warmup: int,
        effective_trade_start: int,
        benchmark_data: pd.DataFrame | pd.Series | None = None,
        tracker: _RuntimeEventTracker | None = None,
        version_info: Any = None,
        eff_logger: StructuredLogger | None = None,
        eff_run_id: str | None = None,
    ) -> BacktestResult:
        """
        Nhánh tương thích cho các custom ExecutionModel được inject trực tiếp
        (ví dụ: ImmediateExecutionModel hoặc MockExecutionModel trong các bài test DI).
        """
        cfg = self.config
        symbol = cfg.instrument.symbol
        account = Account(
            initial_balance=cfg.account.initial_balance,
            base_currency=cfg.account.base_currency,
            account_currency=cfg.account.account_currency,
        )
        account.validate_currency_compatibility(cfg.instrument.quote_currency)
        eff_leverage = (
            cfg.risk.leverage if cfg.risk.leverage is not None else cfg.account.leverage
        )
        portfolio = Portfolio(
            account=account,
            instrument_config=cfg.instrument,
            default_position_mode=cfg.default_position_mode,
            position_mode_by_symbol=cfg.position_mode_by_symbol,
            default_leverage=eff_leverage,
        )
        order_manager = OrderManager()
        translator = SignalTranslator(
            default_quantity=cfg.instrument.lot_size,
            reverse_policy=cfg.reverse_policy,
            position_mode=cfg.default_position_mode,
            position_mode_by_symbol=cfg.position_mode_by_symbol,
        )

        active_directives: dict[str, Any] = {}
        pending_intent: OrderIntent | None = None
        equity_rows: list[dict[str, Any]] = []
        atr_values: list[float] | None = (
            self._compute_causal_atr(df_bars, cfg.risk.atr_period)
            if cfg.risk.use_atr_sl_tp
            else None
        )

        def _commit_custom_fill(fill_obj, b_idx: int) -> None:
            if fill_obj.fill_id in portfolio._processed_fill_ids:
                fill_obj.fill_id = f"{fill_obj.fill_id}-{fill_obj.order_id}"
            portfolio.on_fill(fill_obj, bar_index=b_idx)
            if tracker is not None:
                tracker.sync_orders_and_trades(
                    order_manager, portfolio, fill=fill_obj, fill_bar_index=b_idx
                )

        for i, row in df_bars.iterrows():
            bar_time = pd.Timestamp(row["time"])
            open_price = float(row["open"])
            pos = portfolio.get_position(symbol)

            if i < effective_trade_start:
                equity_rows.append({"time": row.time, "balance": account.balance, "equity": account.balance, "position": 0})
                if tracker is not None:
                    tracker.emit_equity_snapshot(i, bar_time, account.balance, account.balance, portfolio)
                if i == effective_trade_start - 1 and i >= warmup - 1 and i + 1 < len(df_bars):
                    sig = self._emit_bar_signal(exec_mode, strategy, signal_list, i, row, df_bars, symbol, pos.to_view())
                    pending_intent = translator.translate(sig, pos.to_view())
                continue

            current_side_order = OrderSide.BUY if pos.is_long else (OrderSide.SELL if pos.is_short else None)

            if not pos.is_flat and current_side_order is not None:
                gap_intent = self._call_intrabar_exit(
                    self.risk_manager, symbol, current_side_order, pos.entry_price, pos.units, row, active_directives
                )
                if gap_intent and "GAP" in gap_intent.reason:
                    order = order_manager.create_from_intent(gap_intent, bar_time, pos.units, bar_index=i)
                    fill = self.execution_model.execute_order(order, row)
                    if fill:
                        _commit_custom_fill(fill, i)
                        pos = portfolio.get_position(symbol)
                        active_directives.clear()
                        if hasattr(strategy, "on_fill"):
                            strategy.on_fill(FillView.from_fill(fill))

            if pending_intent is not None:
                if not pos.is_flat and pending_intent.reason == "STRATEGY_EXIT":
                    order = order_manager.create_from_intent(pending_intent, bar_time, pos.units, bar_index=i)
                    fill = self.execution_model.execute_order(order, row)
                    if fill:
                        _commit_custom_fill(fill, i)
                        pos = portfolio.get_position(symbol)
                        active_directives.clear()
                        if hasattr(strategy, "on_fill"):
                            strategy.on_fill(FillView.from_fill(fill))
                    rev_sig = pending_intent.metadata.get("reverse_signal") if pending_intent.metadata else None
                    if pos.is_flat and rev_sig is not None:
                        rev_intent = translator.translate(rev_sig, pos.to_view())
                        if rev_intent is not None:
                            rev_needs_sl = cfg.risk.use_atr_sl_tp and rev_intent.stop_loss_price is None and rev_intent.stop_loss_pct is None
                            rev_needs_tp = cfg.risk.use_atr_sl_tp and rev_intent.take_profit_price is None and rev_intent.take_profit_pct is None
                            approved_rev = self._call_approve(
                                self.risk_manager, rev_intent, account.balance, account.equity, open_price
                            )
                            if approved_rev:
                                qty_lots = approved_rev.quantity if approved_rev.quantity is not None else cfg.instrument.lot_size
                                order_units = cfg.instrument.lots_to_units(qty_lots)
                                order = order_manager.create_from_intent(approved_rev, bar_time, order_units, bar_index=i)
                                fill = self.execution_model.execute_order(order, row)
                                if fill:
                                    _commit_custom_fill(fill, i)
                                    pos = portfolio.get_position(symbol)
                                    eff_sl_pct = approved_rev.stop_loss_pct
                                    eff_tp_pct = approved_rev.take_profit_pct
                                    if rev_needs_sl or rev_needs_tp:
                                        dyn_pcts = self._compute_dynamic_atr_sl_tp_pcts(atr_values, i - 1, fill.price)
                                        if dyn_pcts is not None:
                                            if rev_needs_sl:
                                                eff_sl_pct = dyn_pcts[0]
                                            if rev_needs_tp:
                                                eff_tp_pct = dyn_pcts[1]
                                    active_directives = {
                                        "stop_loss_price": approved_rev.stop_loss_price,
                                        "take_profit_price": approved_rev.take_profit_price,
                                        "stop_loss_pct": eff_sl_pct,
                                        "take_profit_pct": eff_tp_pct,
                                    }
                                    if hasattr(strategy, "on_fill"):
                                        strategy.on_fill(FillView.from_fill(fill))
                            elif hasattr(strategy, "on_intent_rejected"):
                                strategy.on_intent_rejected(rev_intent, getattr(self.risk_manager, "last_reject_reason", "RISK_REJECTED"))
                elif pos.is_flat and pending_intent.reason != "STRATEGY_EXIT":
                    pend_needs_sl = cfg.risk.use_atr_sl_tp and pending_intent.stop_loss_price is None and pending_intent.stop_loss_pct is None
                    pend_needs_tp = cfg.risk.use_atr_sl_tp and pending_intent.take_profit_price is None and pending_intent.take_profit_pct is None
                    approved_intent = self._call_approve(
                        self.risk_manager, pending_intent, account.balance, account.equity, open_price
                    )
                    if approved_intent:
                        qty_lots = approved_intent.quantity if approved_intent.quantity is not None else cfg.instrument.lot_size
                        order_units = cfg.instrument.lots_to_units(qty_lots)
                        order = order_manager.create_from_intent(approved_intent, bar_time, order_units, bar_index=i)
                        fill = self.execution_model.execute_order(order, row)
                        if fill:
                            _commit_custom_fill(fill, i)
                            pos = portfolio.get_position(symbol)
                            eff_sl_pct = approved_intent.stop_loss_pct
                            eff_tp_pct = approved_intent.take_profit_pct
                            if pend_needs_sl or pend_needs_tp:
                                dyn_pcts = self._compute_dynamic_atr_sl_tp_pcts(atr_values, i - 1, fill.price)
                                if dyn_pcts is not None:
                                    if pend_needs_sl:
                                        eff_sl_pct = dyn_pcts[0]
                                    if pend_needs_tp:
                                        eff_tp_pct = dyn_pcts[1]
                            active_directives = {
                                "stop_loss_price": approved_intent.stop_loss_price,
                                "take_profit_price": approved_intent.take_profit_price,
                                "stop_loss_pct": eff_sl_pct,
                                "take_profit_pct": eff_tp_pct,
                            }
                            if hasattr(strategy, "on_fill"):
                                strategy.on_fill(FillView.from_fill(fill))
                    elif hasattr(strategy, "on_intent_rejected"):
                        strategy.on_intent_rejected(pending_intent, getattr(self.risk_manager, "last_reject_reason", "RISK_REJECTED"))
            pending_intent = None

            if not pos.is_flat:
                current_side_order = OrderSide.BUY if pos.is_long else OrderSide.SELL
                intrabar_intent = self._call_intrabar_exit(
                    self.risk_manager, symbol, current_side_order, pos.entry_price, pos.units, row, active_directives
                )
                if intrabar_intent:
                    order = order_manager.create_from_intent(intrabar_intent, bar_time, pos.units, bar_index=i)
                    fill = self.execution_model.execute_order(order, row)
                    if fill:
                        _commit_custom_fill(fill, i)
                        pos = portfolio.get_position(symbol)
                        active_directives.clear()
                        if hasattr(strategy, "on_fill"):
                            strategy.on_fill(FillView.from_fill(fill))

            if (
                cfg.risk.max_holding_bars is not None
                and not pos.is_flat
                and pos.opened_bar_index is not None
                and (i - pos.opened_bar_index) >= cfg.risk.max_holding_bars
            ):
                tb_side = OrderSide.SELL if pos.is_long else OrderSide.BUY
                tb_intent = OrderIntent(
                    symbol=symbol,
                    side=tb_side,
                    order_type=OrderType.MARKET,
                    limit_price=float(row["close"]),
                    quantity=pos.quantity,
                    reason="TIME_BARRIER",
                )
                order = order_manager.create_from_intent(tb_intent, bar_time, pos.units, bar_index=i)
                fill = self.execution_model.execute_order(order, row)
                if fill:
                    _commit_custom_fill(fill, i)
                    pos = portfolio.get_position(symbol)
                    active_directives.clear()
                    if hasattr(strategy, "on_fill"):
                        strategy.on_fill(FillView.from_fill(fill))

            pos = portfolio.get_position(symbol)
            current_equity = portfolio.get_equity({symbol: float(row["close"])})
            position_code = 1 if pos.is_long else (-1 if pos.is_short else 0)
            equity_rows.append({
                "time": row.time,
                "balance": account.balance,
                "equity": current_equity,
                "position": position_code,
            })
            if tracker is not None:
                tracker.sync_orders_and_trades(order_manager, portfolio)
                tracker.emit_equity_snapshot(i, bar_time, account.balance, current_equity, portfolio)

            if i + 1 < len(df_bars) and i >= warmup - 1:
                sig = self._emit_bar_signal(exec_mode, strategy, signal_list, i, row, df_bars, symbol, pos.to_view())
                pending_intent = translator.translate(sig, pos.to_view())

        pos = portfolio.get_position(symbol)
        if not pos.is_flat and cfg.force_close_at_end:
            last = df_bars.iloc[-1]
            last_side = OrderSide.SELL if pos.is_long else OrderSide.BUY
            force_intent = OrderIntent(
                symbol=symbol,
                side=last_side,
                order_type=OrderType.MARKET,
                limit_price=float(last["close"]),
                quantity=cfg.instrument.lot_size,
                reason="END_OF_TEST",
            )
            order = order_manager.create_from_intent(force_intent, pd.Timestamp(last["time"]), pos.units, bar_index=len(df_bars) - 1)
            fill = self.execution_model.execute_order(order, last)
            if fill:
                _commit_custom_fill(fill, len(df_bars) - 1)
                pos = portfolio.get_position(symbol)
                active_directives.clear()
                if hasattr(strategy, "on_fill"):
                    strategy.on_fill(FillView.from_fill(fill))
            equity_rows[-1].update(balance=account.balance, equity=account.balance, position=0)

        equity_df = pd.DataFrame(equity_rows)
        trades_df = portfolio.trades_to_dataframe()
        orders_df = order_manager.to_dataframe()
        events_df = order_manager.events_to_dataframe()
        ledger_df = account.ledger.to_dataframe()
        if len(df_bars) > 0:
            last_q_df = self.spread_model.to_quote_frame(df_bars.iloc[[-1]], price_type=cfg.spread.price_type, symbol=symbol)
            last_q = QuoteBar.from_series(last_q_df.iloc[0], symbol=symbol)
            open_positions_df = portfolio.open_positions_to_dataframe({symbol: last_q})
        else:
            open_positions_df = portfolio.open_positions_to_dataframe()
        allocations_df = portfolio.trade_allocations_to_dataframe()
        risk_events_df = (
            self.risk_manager.audit_log.to_dataframe()
            if hasattr(self.risk_manager, "audit_log")
            else pd.DataFrame()
        )

        eff_bench = benchmark_data
        if (
            eff_bench is None
            and cfg.analytics.enable_buy_and_hold_benchmark
            and not df_bars.empty
            and "close" in df_bars.columns
        ):
            eff_bench = build_buy_and_hold_benchmark(
                df_bars,
                initial_balance=cfg.account.initial_balance,
                effective_trade_start=effective_trade_start,
                price_col="close",
            )

        analytics_res = build_analytics_result(
            {
                "equity": equity_df,
                "trades": trades_df,
                "ledger": ledger_df,
                "open_positions": open_positions_df,
                "final_balance": account.balance,
                "config": cfg,
            },
            cfg,
            benchmark_data=eff_bench,
        )

        result_obj = BacktestResult(
            equity=equity_df,
            trades=trades_df,
            orders=orders_df,
            metrics=analytics_res.metrics,
            config=cfg,
            strategy_name=strategy.name,
            strategy_parameters=strategy.get_parameters(),
            signal_log=translator.signal_log,
            effective_trade_start=effective_trade_start,
            order_events=events_df,
            ledger=ledger_df,
            open_positions=open_positions_df,
            trade_allocations=allocations_df,
            risk_events=risk_events_df,
            returns_series=analytics_res.returns_series,
            drawdown_series=analytics_res.drawdown_series,
            drawdown_episodes=analytics_res.drawdown_episodes,
            period_stats=analytics_res.monthly_stats,
            monthly_return_matrix=analytics_res.monthly_return_matrix,
            benchmark_equity=analytics_res.benchmark_series,
            accounting_reconciliation=analytics_res.reconciliation,
            version_info=version_info,
        )
        if eff_logger is not None:
            eff_logger.info(
                "RUN_COMPLETE",
                f"Completed backtest for '{strategy.name}': final_balance={result_obj.final_balance:.4f}, trades={len(trades_df)}",
                run_id=eff_run_id,
                strategy=strategy.name,
                final_balance=result_obj.final_balance,
                final_equity=result_obj.final_equity,
                total_trades=len(trades_df),
                total_orders=len(orders_df),
            )
        return result_obj
