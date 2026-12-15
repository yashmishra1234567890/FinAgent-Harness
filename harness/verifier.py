from decimal import Decimal, ROUND_HALF_UP
from typing import List, Dict
from dataclasses import dataclass
from harness.schemas import FinancialReportExtraction


def _to_decimal(val: float) -> Decimal:
    return Decimal(str(val))


@dataclass
class VerificationResult:
    passed: bool
    errors: List[str]
    computed_values: Dict[str, float]


class FinancialVerifier:
    def __init__(self, tolerance: float = 0.01):
        self.tolerance = _to_decimal(tolerance)

    def verify_report(self, report: FinancialReportExtraction) -> VerificationResult:
        errors: List[str] = []
        computed: Dict[str, float] = {}

        # 1. Currency Consistency Check
        currencies = {m.currency for m in report.metrics}
        if len(currencies) > 1:
            errors.append(
                f"Currency mismatch detected: {currencies}. Cannot sum mixed currencies."
            )

        # 2. Deterministic Decimal Sum vs Reported Total Check
        raw_sum = sum((_to_decimal(m.value) for m in report.metrics), Decimal("0"))
        calculated_sum = raw_sum.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        reported_total = _to_decimal(report.reported_total)

        computed["calculated_sum"] = float(calculated_sum)
        diff = abs(calculated_sum - reported_total)

        if diff > self.tolerance:
            errors.append(
                f"Reconciliation failed: Sum of metrics ({calculated_sum}) != "
                f"Reported total ({reported_total}). Discrepancy: {diff:.2f}"
            )

        return VerificationResult(
            passed=len(errors) == 0,
            errors=errors,
            computed_values=computed,
        )

    def check_covenant_ratio(
        self,
        numerator: float,
        denominator: float,
        max_allowed: float,
        ratio_name: str = "Debt/EBITDA",
    ) -> VerificationResult:
        errors: List[str] = []
        num_d = _to_decimal(numerator)
        den_d = _to_decimal(denominator)
        max_d = _to_decimal(max_allowed)

        if den_d <= 0:
            return VerificationResult(
                passed=False,
                errors=[
                    f"Invalid denominator ({denominator}) for {ratio_name}. "
                    "Possible negative EBITDA or zero division."
                ],
                computed_values={},
            )

        actual_ratio = (num_d / den_d).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if actual_ratio > max_d:
            errors.append(
                f"Covenant breach on {ratio_name}: Actual {actual_ratio}x exceeds max allowed {max_d}x."
            )

        return VerificationResult(
            passed=len(errors) == 0,
            errors=errors,
            computed_values={ratio_name: float(actual_ratio)},
        )