"""Unit tests cho I5 – Property-Based Testing (12 Financial Invariants)."""
from __future__ import annotations

import copy
import pytest

from quant_backtester.engine import BacktestEngine
from quant_backtester.testing.property_testing import (
    PropertyFailureReport,
    RandomBacktestScenarioGenerator,
    ScenarioReplayStrategy,
    run_property_test_suite,
    verify_all_financial_invariants,
)


def test_property_suite_30_seeded_scenarios_satisfy_all_12_invariants():
    report = run_property_test_suite(n_scenarios=30, seed=20261116)
    if report.failures:
        pytest.fail(report.failures[0].format_text())
    assert report.passed == 30
    assert report.failed == 0


def test_scenario_generator_reproduces_exact_same_scenario_from_seed_and_index():
    sc_a = RandomBacktestScenarioGenerator(seed=777).generate(scenario_index=5)
    sc_b = RandomBacktestScenarioGenerator(seed=777).generate(scenario_index=5)
    assert sc_a.market_data.equals(sc_b.market_data)
    assert sc_a.config_summary == sc_b.config_summary
    assert set(sc_a.signals_by_bar.keys()) == set(sc_b.signals_by_bar.keys())


def test_invariant_verifier_catches_injected_accounting_and_causal_violations():
    sc = RandomBacktestScenarioGenerator(seed=20261116).generate(0)
    res = BacktestEngine(sc.config).run(sc.market_data, ScenarioReplayStrategy(sc.signals_by_bar))

    # 1. Phá vỡ Equity Identity
    bad_eq = copy.deepcopy(res)
    bad_eq.equity.loc[bad_eq.equity.index[-1], "equity"] += 5.0
    ok, inv, _ = verify_all_financial_invariants(bad_eq)
    assert not ok
    assert inv == "INV2_EQUITY_IDENTITY"

    # 2. Phá vỡ Drawdown Non-Positivity
    bad_dd = copy.deepcopy(res)
    bad_dd.drawdown_series.loc[0, "drawdown_pct"] = 1.5
    ok2, inv2, _ = verify_all_financial_invariants(bad_dd)
    assert not ok2
    assert inv2 == "INV10_DRAWDOWN_BOUNDS"

    # Kiểm tra format báo cáo tái hiện lỗi
    rep = PropertyFailureReport(
        seed=sc.seed,
        scenario_index=sc.scenario_index,
        invariant_name=inv,
        config_summary=sc.config_summary,
        failure_details="equity mismatch",
        reproduction_command="pytest -k test_property",
    )
    txt = rep.format_text()
    assert "seed: 20261116" in txt
    assert "scenario_index: 0" in txt
    assert "invariant: INV2_EQUITY_IDENTITY" in txt
