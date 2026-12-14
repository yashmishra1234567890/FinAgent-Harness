from typing import List, Dict, Any
from dataclasses import dataclass
from harness.schemas import FinancialReportExtraction

@dataclass
class VerificationResult:
    passed: bool
    errors: List[str]
    computed_values: Dict[str, float]

class FinancialVerifier:
    def __init__(self, tolerance: float = 0.01):
        self.tolerance = tolerance

    def verify_report(self, report: FinancialReportExtraction) -> VerificationResult:
        errors: List[str] = []
        computed: Dict[str, float] = {}

        # 1. Currency Consistency Check
        currencies = {m.currency for m in report.metrics}
        if len(currencies) > 1:
            errors.append(
                f"Currency mismatch detected: {currencies}. Cannot sum mixed currencies."
            )

        # 2. Deterministic Sum vs Reported Total Check
        calculated_sum = round(sum(m.value for m in report.metrics), 2)
        computed["calculated_sum"] = calculated_sum
        diff = abs(calculated_sum - report.reported_total)

        if diff > self.tolerance:
            errors.append(
                f"Reconciliation failed: Sum of metrics ({calculated_sum}) != "
                f"Reported total ({report.reported_total}). Discrepancy: {diff:.2f}"
            )

        return VerificationResult(
            passed=len(errors) == 0,
            errors=errors,
            computed_values=computed
        )

    def check_covenant_ratio(
        self,
        numerator: float,
        denominator: float,
        max_allowed: float,
        ratio_name: str = "Debt/EBITDA"
    ) -> VerificationResult:
        errors: List[str] = []

        if denominator <= 0:
            return VerificationResult(
                passed=False,
                errors=[f"Invalid denominator ({denominator}) for {ratio_name}. Possible negative EBITDA or zero division."],
                computed_values={}
            )

        actual_ratio = round(numerator / denominator, 2)
        if actual_ratio > max_allowed:
            errors.append(
                f"Covenant breach on {ratio_name}: Actual {actual_ratio}x exceeds max allowed {max_allowed}x."
            )

        return VerificationResult(
            passed=len(errors) == 0,
            errors=errors,
            computed_values={ratio_name: actual_ratio}
        )