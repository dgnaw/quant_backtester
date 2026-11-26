"""Gate 05 – Automated Testing & Quality Gate Report."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Gate05Status(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"
    SKIPPED = "SKIPPED"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class Gate05ItemReport:
    item_id: str      # I1..I8
    name: str
    status: Gate05Status
    required: bool = True
    details: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class Gate05QualityReport:
    unit_test_report: Gate05ItemReport
    integration_test_report: Gate05ItemReport
    golden_test_report: Gate05ItemReport
    edge_case_report: Gate05ItemReport
    property_test_report: Gate05ItemReport
    determinism_report: Gate05ItemReport
    coverage_report: Gate05ItemReport
    documentation_report: Gate05ItemReport
    final_status: Gate05Status
    gate_05_passed: bool
    blocking_reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def all_items(self) -> list[Gate05ItemReport]:
        return [
            self.unit_test_report,
            self.integration_test_report,
            self.golden_test_report,
            self.edge_case_report,
            self.property_test_report,
            self.determinism_report,
            self.coverage_report,
            self.documentation_report,
        ]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "final_status": self.final_status.value,
            "gate_05_passed": self.gate_05_passed,
            "items": {
                item.item_id: {
                    "name": item.name,
                    "status": item.status.value,
                    "required": item.required,
                    "details": item.details,
                    "metrics": dict(item.metrics),
                }
                for item in self.all_items()
            },
            "blocking_reasons": list(self.blocking_reasons),
            "notes": list(self.notes),
        }


def assemble_gate05_report(
    *,
    unit_test_report: Gate05ItemReport,
    integration_test_report: Gate05ItemReport,
    golden_test_report: Gate05ItemReport,
    edge_case_report: Gate05ItemReport,
    property_test_report: Gate05ItemReport,
    determinism_report: Gate05ItemReport,
    coverage_report: Gate05ItemReport,
    documentation_report: Gate05ItemReport,
    notes: list[str] | None = None,
) -> Gate05QualityReport:
    """
    Tổng hợp Gate05QualityReport theo nguyên tắc:
    - KHÔNG xem SKIPPED, NOT_RUN hoặc INCONCLUSIVE là PASS.
    - Gate 05 chỉ PASS khi toàn bộ các hạng mục bắt buộc đạt PASS.
    """
    items = [
        unit_test_report,
        integration_test_report,
        golden_test_report,
        edge_case_report,
        property_test_report,
        determinism_report,
        coverage_report,
        documentation_report,
    ]
    blocking: list[str] = []
    has_fail = False
    has_non_pass_required = False

    for item in items:
        if item.required and item.status != Gate05Status.PASS:
            has_non_pass_required = True
            blocking.append(f"{item.item_id} ({item.name}): {item.status.value} - {item.details}")
        if item.status == Gate05Status.FAIL:
            has_fail = True

    if has_fail:
        final_status = Gate05Status.FAIL
    elif has_non_pass_required:
        # Phân biệt FAIL với trạng thái chưa đủ điều kiện (NOT_RUN / SKIPPED / INCONCLUSIVE)
        non_pass_statuses = {i.status for i in items if i.required and i.status != Gate05Status.PASS}
        if Gate05Status.INCONCLUSIVE in non_pass_statuses:
            final_status = Gate05Status.INCONCLUSIVE
        elif Gate05Status.SKIPPED in non_pass_statuses:
            final_status = Gate05Status.SKIPPED
        else:
            final_status = Gate05Status.NOT_RUN
    else:
        final_status = Gate05Status.PASS

    default_notes = [
        "Gate 05 xác nhận hệ thống vượt qua bộ kiểm thử kỹ thuật và chất lượng phần mềm V1.0-V1.1.",
        "Gate 05 không chứng minh chiến lược có lợi nhuận tương lai hay sẵn sàng giao dịch vốn thật.",
    ]
    return Gate05QualityReport(
        unit_test_report=unit_test_report,
        integration_test_report=integration_test_report,
        golden_test_report=golden_test_report,
        edge_case_report=edge_case_report,
        property_test_report=property_test_report,
        determinism_report=determinism_report,
        coverage_report=coverage_report,
        documentation_report=documentation_report,
        final_status=final_status,
        gate_05_passed=(final_status == Gate05Status.PASS),
        blocking_reasons=blocking,
        notes=notes if notes is not None else default_notes,
    )
