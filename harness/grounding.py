import re
from decimal import Decimal, InvalidOperation
from typing import Dict, List
from dataclasses import dataclass
from harness.schemas import FinancialReportExtraction


@dataclass
class GroundingResult:
    passed: bool
    ungrounded_metrics: List[str]
    errors: List[str]


class CitationGrounder:
    # Matches standalone numbers including optional sign/parentheses and commas (e.g. $1,250.00, (400.50), -25)
    _NUMBER_TOKEN_RE = re.compile(
        r"(?<![\d.])(\(?\s*-?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*\)?)(?![\d.])"
    )

    def _normalize(self, text: str) -> str:
        """Extra spaces, newlines aur casing normalize karta hai."""
        return re.sub(r"\s+", " ", text).strip().lower()

    def _extract_numeric_tokens(self, text: str) -> List[Decimal]:
        tokens: List[Decimal] = []
        for match in self._NUMBER_TOKEN_RE.findall(text):
            raw = match.strip()
            is_accounting_neg = raw.startswith("(") and raw.endswith(")")
            cleaned = raw.strip("()").replace(",", "").replace(" ", "")
            try:
                val = Decimal(cleaned)
                if is_accounting_neg and val > 0:
                    val = -val
                tokens.append(val)
            except InvalidOperation:
                continue
        return tokens

    def _value_in_text(self, value: float, text: str) -> bool:
        """Token-aware numeric match: avoids substring false positives like 100 in 1000."""
        target = Decimal(str(value))
        return any(token == target for token in self._extract_numeric_tokens(text))

    def verify_grounding(
        self,
        report: FinancialReportExtraction,
        source_pages: Dict[int, str],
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

            # 3. Token-aware numeric presence check in the cited quote
            if not self._value_in_text(metric.value, quote):
                ungrounded.append(metric.name)
                errors.append(
                    f"Number mismatch for '{metric.name}': Value {metric.value} not present in cited quote '{quote}'."
                )

        return GroundingResult(
            passed=len(errors) == 0,
            ungrounded_metrics=ungrounded,
            errors=errors,
        )