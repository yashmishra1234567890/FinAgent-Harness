import re
from typing import Dict, List
from dataclasses import dataclass
from harness.schemas import FinancialReportExtraction

@dataclass
class GroundingResult:
    passed: bool
    ungrounded_metrics: List[str]
    errors: List[str]

class CitationGrounder:
    def _normalize(self, text: str) -> str:
        """Extra spaces, newlines aur casing normalize karta hai."""
        return re.sub(r"\s+", " ", text).strip().lower()

    def _value_in_text(self, value: float, text: str) -> bool:
        """Check karta hai ki number (e.g. 1250.0, 1,250, 1250.00) text mein hai ya nahi."""
        candidates = {
            f"{value:.2f}",
            f"{value:,.2f}",
            f"{value:g}",
            f"{value:,.0f}" if value.is_integer() else f"{value:,}",
        }
        return any(c in text for c in candidates)

    def verify_grounding(
        self,
        report: FinancialReportExtraction,
        source_pages: Dict[int, str]
    ) -> GroundingResult:
        errors: List[str] = []
        ungrounded: List[str] = []

        for metric in report.metrics:
            page_num = metric.citation.page_number
            quote = metric.citation.exact_quote

            # 1. Check page exists
            if page_num not in source_pages:
                ungrounded.append(metric.name)
                errors.append(
                    f"Hallucinated page for '{metric.name}': Page {page_num} does not exist."
                )
                continue

            page_text = source_pages[page_num]
            norm_page = self._normalize(page_text)
            norm_quote = self._normalize(quote)

            # 2. Check exact quote exists on that page
            if norm_quote not in norm_page:
                ungrounded.append(metric.name)
                errors.append(
                    f"Hallucinated citation for '{metric.name}': Quote '{quote}' not found on page {page_num}."
                )
                continue

            # 3. Check extracted number actually appears in the quote
            if not self._value_in_text(metric.value, quote):
                ungrounded.append(metric.name)
                errors.append(
                    f"Number mismatch for '{metric.name}': Value {metric.value} not present in cited quote '{quote}'."
                )

        return GroundingResult(
            passed=len(errors) == 0,
            ungrounded_metrics=ungrounded,
            errors=errors
        )