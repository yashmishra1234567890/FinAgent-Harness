from harness.schemas import FinancialReportExtraction, FinancialMetric, Citation
from harness.verifier import FinancialVerifier

def _dummy_citation():
    return Citation(page_number=1, exact_quote="Sample financial table line item")

def test_reconciliation_catches_llm_math_error():
    verifier = FinancialVerifier()
    # LLM ne 100 + 250 = 400 (galat total) report kar diya
    report = FinancialReportExtraction(
        entity_name="Acme Corp",
        metrics=[
            FinancialMetric(name="Q1 Revenue", value=100.0, citation=_dummy_citation()),
            FinancialMetric(name="Q2 Revenue", value=250.0, citation=_dummy_citation()),
        ],
        reported_total=400.0
    )

    result = verifier.verify_report(report)
    assert result.passed is False
    assert "Reconciliation failed" in result.errors[0]
    assert result.computed_values["calculated_sum"] == 350.0

def test_catches_mixed_currency_sum():
    verifier = FinancialVerifier()
    report = FinancialReportExtraction(
        entity_name="Global Corp",
        metrics=[
            FinancialMetric(name="US Sales", value=100.0, currency="USD", citation=_dummy_citation()),
            FinancialMetric(name="EU Sales", value=100.0, currency="EUR", citation=_dummy_citation()),
        ],
        reported_total=200.0
    )

    result = verifier.verify_report(report)
    assert result.passed is False
    assert "Currency mismatch" in result.errors[0]

def test_covenant_breach_detection():
    verifier = FinancialVerifier()
    # Debt = 450, EBITDA = 100 -> 4.5x (Limit: 4.0x)
    res = verifier.check_covenant_ratio(numerator=450.0, denominator=100.0, max_allowed=4.0)
    assert res.passed is False
    assert "Covenant breach" in res.errors[0]
    assert res.computed_values["Debt/EBITDA"] == 4.5