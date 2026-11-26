"""I7 – Runtime Core Code Coverage Collector & Markdown Report Generator."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Sequence

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {"tests", "testing", "examples", "docs", "__pycache__", ".pytest_cache"}
EXCLUDED_FILES = {"strategy_template.py"}


@dataclass(frozen=True)
class ModuleCoverageRecord:
    module_path: str
    package_name: str
    executable_lines: tuple[int, ...]
    covered_lines: tuple[int, ...]
    missing_lines: tuple[int, ...]
    coverage_pct: float


@dataclass
class CoreCoverageSummary:
    generated_at_utc: str
    backend_used: str
    command_executed: str
    total_statements: int
    total_covered: int
    total_missing: int
    overall_coverage_pct: float
    package_summary: list[dict[str, object]] = field(default_factory=list)
    module_records: list[ModuleCoverageRecord] = field(default_factory=list)
    low_coverage_modules: list[ModuleCoverageRecord] = field(default_factory=list)


def discover_core_files(root: Path = PACKAGE_ROOT) -> list[Path]:
    core_files: list[Path] = []
    for py_path in sorted(root.rglob("*.py")):
        rel = py_path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in rel.parts):
            continue
        if rel.name in EXCLUDED_FILES:
            continue
        core_files.append(py_path)
    return core_files


def extract_executable_lines(py_path: Path) -> tuple[int, ...]:
    """
    Trích tập dòng lệnh thực thi của file bằng compile code object `co_lines()`,
    phản ánh chính xác từng dòng sinh bytecode của CPython (bỏ docstring, comment, dòng trống).
    """
    source = py_path.read_text(encoding="utf-8")
    code_obj = compile(source, str(py_path), "exec")
    lines: set[int] = set()

    def _walk_code(co) -> None:
        for _, _, lineno in co.co_lines():
            if lineno is not None and lineno > 0:
                lines.add(int(lineno))
        for const in co.co_consts:
            if isinstance(const, type(code_obj)):
                _walk_code(const)

    _walk_code(code_obj)
    return tuple(sorted(lines))


def format_line_ranges(lines: Sequence[int]) -> str:
    if not lines:
        return "-"
    sorted_l = sorted(set(int(x) for x in lines))
    ranges: list[str] = []
    start = prev = sorted_l[0]
    for cur in sorted_l[1:]:
        if cur == prev + 1:
            prev = cur
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = cur
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(ranges[:12]) + (" ..." if len(ranges) > 12 else "")


def _classify_package(rel_path: Path) -> str:
    if len(rel_path.parts) == 1:
        return "core_root"
    return rel_path.parts[0]


def _run_with_coverage_py(test_targets: Sequence[str], root: Path) -> tuple[str, str, dict[str, set[int]]]:
    import coverage  # type: ignore

    cmd_str = f"coverage run -m pytest {' '.join(test_targets)}"
    cov = coverage.Coverage(source=[str(root)], omit=["*/tests/*", "*/testing/*", "*/examples/*"])
    cov.start()
    import pytest

    pytest.main([str(root / t) if not Path(t).is_absolute() else t for t in test_targets])
    cov.stop()
    cov.save()
    data = cov.get_data()
    executed: dict[str, set[int]] = {}
    for file_str in data.measured_files():
        p = str(Path(file_str).resolve())
        executed[p] = set(data.lines(file_str) or [])
    return "coverage.py", cmd_str, executed


def _run_with_cpython_tracer(test_targets: Sequence[str], root: Path) -> tuple[str, str, dict[str, set[int]]]:
    """
    Chạy pytest trong subprocess dùng sys.monitoring (PEP 669, Python 3.12+)
    với return DISABLE để đo 100% chính xác từng dòng Core thực sự được thực thi
    mà gần như không làm chậm các vòng lặp pandas/numpy/backtest.
    Fallback sang sys.settrace nếu Python < 3.12.
    """
    out_json = root / ".pytest_cache" / "runtime_coverage_lines.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    parent_dir = str(root.parent)
    resolved_targets = [str((root / t).resolve()) for t in test_targets]
    core_dir_str = str(root.resolve())

    runner_code = f"""
import json, pathlib, pytest, sys
CORE_DIR = pathlib.Path({core_dir_str!r}).resolve()
EXCL = {{"tests", "testing", "examples", "docs", "__pycache__", ".pytest_cache"}}
EXCL_FILES = {{"strategy_template.py"}}
EXECUTED = {{}}
PATH_CACHE = {{}}

def resolve_core_path(fn):
    cached = PATH_CACHE.get(fn)
    if cached is not None:
        return cached
    res = ""
    if "quant_backtester" in fn:
        try:
            p = pathlib.Path(fn).resolve()
            rel = p.relative_to(CORE_DIR)
            if not any(part in EXCL for part in rel.parts) and p.name not in EXCL_FILES:
                res = str(p)
        except Exception:
            res = ""
    PATH_CACHE[fn] = res
    return res

if hasattr(sys, "monitoring"):
    mon = sys.monitoring
    tid = mon.COVERAGE_ID
    mon.use_tool_id(tid, "quant_backtester_cov")
    DISABLE = mon.DISABLE

    def on_line(code, lineno):
        rp = resolve_core_path(code.co_filename)
        if rp:
            s = EXECUTED.get(rp)
            if s is None:
                s = set()
                EXECUTED[rp] = s
            s.add(lineno)
        return DISABLE

    mon.register_callback(tid, mon.events.LINE, on_line)
    mon.set_events(tid, mon.events.LINE)
    rc = pytest.main({resolved_targets!r} + ["-q"])
    mon.set_events(tid, 0)
    mon.free_tool_id(tid)
else:
    def tracer(frame, event, arg):
        if event == "line":
            rp = resolve_core_path(frame.f_code.co_filename)
            if rp:
                s = EXECUTED.get(rp)
                if s is None:
                    s = set()
                    EXECUTED[rp] = s
                s.add(frame.f_lineno)
        return tracer
    sys.settrace(tracer)
    rc = pytest.main({resolved_targets!r} + ["-q"])
    sys.settrace(None)

with open({str(out_json)!r}, "w", encoding="utf-8") as f:
    json.dump({{k: sorted(v) for k, v in EXECUTED.items()}}, f)
sys.exit(rc)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = parent_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", runner_code],
        cwd=parent_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(
            f"Runtime coverage subprocess thất bại (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
        )
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    executed = {str(Path(k).resolve()): set(int(ln) for ln in v) for k, v in raw.items()}
    cmd_str = f"python -m quant_backtester.testing.coverage_runner {' '.join(test_targets)}"
    backend_name = "cpython_sys_monitoring" if hasattr(sys, "monitoring") else "cpython_settrace"
    return backend_name, cmd_str, executed


def measure_core_coverage(
    test_targets: Sequence[str] = ("tests",),
    root: Path = PACKAGE_ROOT,
    low_coverage_threshold: float = 85.0,
) -> CoreCoverageSummary:
    """Đo độ phủ thực thi thực tế của phần Core và trả về CoreCoverageSummary."""
    try:
        import coverage  # noqa: F401

        backend, cmd_str, executed_map = _run_with_coverage_py(test_targets, root)
    except ImportError:
        backend, cmd_str, executed_map = _run_with_cpython_tracer(test_targets, root)

    core_files = discover_core_files(root)
    records: list[ModuleCoverageRecord] = []
    pkg_agg: dict[str, dict[str, int]] = {}

    for py_path in core_files:
        resolved = str(py_path.resolve())
        rel = py_path.relative_to(root)
        pkg = _classify_package(rel)
        exec_lines = set(extract_executable_lines(py_path))
        if not exec_lines:
            continue
        raw_hit = executed_map.get(resolved, set())
        covered = sorted(exec_lines.intersection(raw_hit))
        missing = sorted(exec_lines.difference(raw_hit))
        pct = (len(covered) / float(len(exec_lines))) * 100.0 if exec_lines else 100.0

        rec = ModuleCoverageRecord(
            module_path=rel.as_posix(),
            package_name=pkg,
            executable_lines=tuple(sorted(exec_lines)),
            covered_lines=tuple(covered),
            missing_lines=tuple(missing),
            coverage_pct=pct,
        )
        records.append(rec)
        bucket = pkg_agg.setdefault(pkg, {"statements": 0, "covered": 0, "missing": 0, "modules": 0})
        bucket["statements"] += len(exec_lines)
        bucket["covered"] += len(covered)
        bucket["missing"] += len(missing)
        bucket["modules"] += 1

    total_stmts = sum(len(r.executable_lines) for r in records)
    total_cov = sum(len(r.covered_lines) for r in records)
    total_miss = sum(len(r.missing_lines) for r in records)
    overall_pct = (total_cov / float(total_stmts)) * 100.0 if total_stmts > 0 else 0.0

    pkg_rows = []
    for pkg_name in sorted(pkg_agg.keys()):
        b = pkg_agg[pkg_name]
        pct = (b["covered"] / float(b["statements"])) * 100.0 if b["statements"] > 0 else 0.0
        pkg_rows.append(
            {
                "package": pkg_name,
                "modules": b["modules"],
                "statements": b["statements"],
                "covered": b["covered"],
                "missing": b["missing"],
                "coverage_pct": pct,
            }
        )

    low_mods = [r for r in records if r.coverage_pct < low_coverage_threshold]
    return CoreCoverageSummary(
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        backend_used=backend,
        command_executed=cmd_str,
        total_statements=total_stmts,
        total_covered=total_cov,
        total_missing=total_miss,
        overall_coverage_pct=overall_pct,
        package_summary=pkg_rows,
        module_records=records,
        low_coverage_modules=low_mods,
    )


def render_coverage_markdown(summary: CoreCoverageSummary) -> str:
    lines = [
        "# CORE CODE COVERAGE REPORT (`quant_backtester`)",
        "",
        f"- **Ngày tạo báo cáo:** {summary.generated_at_utc}",
        "- **Phiên bản Core:** V1.0-V1.1",
        f"- **Công cụ đo (Backend):** `{summary.backend_used}`",
        f"- **Lệnh thực thi:** `{summary.command_executed}`",
        f"- **Tổng số câu lệnh thực thi (Statements):** {summary.total_statements}",
        f"- **Đã phủ (Covered):** {summary.total_covered}",
        f"- **Chưa phủ (Missing):** {summary.total_missing}",
        f"- **Tổng độ phủ Core:** **{summary.overall_coverage_pct:.2f}%**",
        "",
        "---",
        "",
        "## 1. Độ phủ theo từng Package",
        "",
        "| Package | Số Modules | Statements | Covered | Missing | Coverage (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.package_summary:
        lines.append(
            f"| `{row['package']}` | {row['modules']} | {row['statements']} | "
            f"{row['covered']} | {row['missing']} | {row['coverage_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Chi tiết từng Module Core",
            "",
            "| Module | Statements | Covered | Missing | Coverage (%) | Vùng dòng chưa phủ |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for rec in summary.module_records:
        lines.append(
            f"| `{rec.module_path}` | {len(rec.executable_lines)} | {len(rec.covered_lines)} | "
            f"{len(rec.missing_lines)} | {rec.coverage_pct:.2f}% | {format_line_ranges(rec.missing_lines)} |"
        )

    lines.extend(["", "## 3. Các Module dưới ngưỡng mục tiêu (< 85%)", ""])
    if summary.low_coverage_modules:
        for rec in summary.low_coverage_modules:
            lines.append(
                f"- `{rec.module_path}`: **{rec.coverage_pct:.2f}%** "
                f"(chưa phủ {len(rec.missing_lines)} dòng: {format_line_ranges(rec.missing_lines)})"
            )
    else:
        lines.append("- Tất cả các module Core đều đạt từ ngưỡng **≥ 85.00%** trở lên.")

    lines.extend(
        [
            "",
            "## 4. Kết luận & Lưu ý",
            "",
            "- Báo cáo được đo bằng dòng lệnh thực sự được CPU thực thi trong quá trình chạy bộ kiểm thử `pytest`, loại trừ thư mục `tests/`, `testing/`, `examples/`, `docs/`.",
            "- Độ phủ dòng lệnh cao hỗ trợ phát hiện mã chết hoặc nhánh chưa test, nhưng phải đi kèm Golden Tests, Edge-Case Matrix và 12 Financial Invariants để bảo đảm tính đúng đắn nghiệp vụ.",
            "",
        ]
    )
    return "\n".join(lines)


def write_coverage_report(
    output_path: Path | None = None,
    test_targets: Sequence[str] = ("tests",),
) -> tuple[CoreCoverageSummary, Path]:
    summary = measure_core_coverage(test_targets=test_targets)
    out = output_path if output_path is not None else (PACKAGE_ROOT / "COVERAGE_REPORT.md")
    out.write_text(render_coverage_markdown(summary), encoding="utf-8")
    return summary, out


if __name__ == "__main__":
    targets = tuple(sys.argv[1:]) if len(sys.argv) > 1 else ("tests",)
    summ, path = write_coverage_report(test_targets=targets)
    print(f"Wrote {path} ({summ.overall_coverage_pct:.2f}% over {summ.total_statements} statements)")
