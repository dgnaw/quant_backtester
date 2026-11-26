"""Unit tests cho I7 – Core Coverage Analyzer & Gate 05 Quality Report Contract."""
from __future__ import annotations

from quant_backtester.testing.coverage_runner import (
    discover_core_files,
    extract_executable_lines,
    format_line_ranges,
)
from quant_backtester.testing.gate05_report import (
    Gate05ItemReport,
    Gate05QualityReport,
    Gate05Status,
    assemble_gate05_report,
)


def _pass_item(item_id: str, name: str) -> Gate05ItemReport:
    return Gate05ItemReport(item_id=item_id, name=name, status=Gate05Status.PASS, required=True, details="OK")


def test_coverage_discovery_and_line_range_formatter():
    core_files = discover_core_files()
    rel_paths = {p.name for p in core_files}
    assert "engine.py" in rel_paths
    assert "config.py" in rel_paths
    assert "property_testing.py" not in rel_paths
    assert "golden_datasets.py" not in rel_paths

    engine_path = next(p for p in core_files if p.name == "engine.py")
    exec_lines = extract_executable_lines(engine_path)
    assert len(exec_lines) > 100
    assert format_line_ranges([1, 2, 3, 7, 10, 11]) == "1-3, 7, 10-11"
    assert format_line_ranges([]) == "-"


def test_gate05_report_strict_status_rules_never_treat_skipped_or_not_run_as_pass():
    base_kwargs = {
        "unit_test_report": _pass_item("I1", "Unit Tests"),
        "integration_test_report": _pass_item("I2", "Lifecycle Integration"),
        "golden_test_report": _pass_item("I3", "Golden Tests"),
        "edge_case_report": _pass_item("I4", "Edge Cases"),
        "property_test_report": _pass_item("I5", "Property Invariants"),
        "determinism_report": _pass_item("I6", "Determinism"),
        "coverage_report": _pass_item("I7", "Coverage"),
        "documentation_report": _pass_item("I8", "Documentation"),
    }

    rep_pass = assemble_gate05_report(**base_kwargs)
    assert rep_pass.final_status == Gate05Status.PASS
    assert rep_pass.gate_05_passed

    # SKIPPED không được coi là PASS
    kw_skip = dict(base_kwargs)
    kw_skip["coverage_report"] = Gate05ItemReport("I7", "Coverage", Gate05Status.SKIPPED, required=True, details="Skipped")
    rep_skip = assemble_gate05_report(**kw_skip)
    assert rep_skip.final_status == Gate05Status.SKIPPED
    assert not rep_skip.gate_05_passed

    # INCONCLUSIVE / NOT_RUN không được coi là PASS
    kw_not_run = dict(base_kwargs)
    kw_not_run["property_test_report"] = Gate05ItemReport("I5", "Property", Gate05Status.NOT_RUN, required=True, details="Not run")
    rep_nr = assemble_gate05_report(**kw_not_run)
    assert rep_nr.final_status == Gate05Status.NOT_RUN
    assert not rep_nr.gate_05_passed

    # FAIL đánh sập Gate 05 ngay lập tức
    kw_fail = dict(base_kwargs)
    kw_fail["golden_test_report"] = Gate05ItemReport("I3", "Golden", Gate05Status.FAIL, required=True, details="Mismatch")
    rep_fail = assemble_gate05_report(**kw_fail)
    assert rep_fail.final_status == Gate05Status.FAIL
    assert not rep_fail.gate_05_passed
    assert "I3" in rep_fail.blocking_reasons[0]
