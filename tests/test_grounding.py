from harness.schemas import FinancialReportExtraction, FinancialMetric, Citation
from harness.grounding import CitationGrounder

SOURCE_DOC = {
    1: "Acme Corp Q1 Financial Statement. Total Revenue was $1,250.00 million. Operating Expenses were $800.00 million.",
    2: "Debt Schedule: Senior Term Loan stands at $450.00 million."
}

def test_valid_citation_passes():
    grounder = CitationGrounder()
    report = FinancialReportExtraction(
        entity_name="Acme Corp",
        metrics=[
            FinancialMetric(
                name="Total Revenue",
                value=1250.0,
                citation=Citation(page_number=1, exact_quote="Total Revenue was $1,250.00 million.")
            )
        ],
        reported_total=1250.0
    )

    res = grounder.verify_grounding(report, SOURCE_DOC)
    assert res.passed is True
    assert res.errors == []

def test_catches_hallucinated_quote():
    grounder = CitationGrounder()
    report = FinancialReportExtraction(
        entity_name="Acme Corp",
        metrics=[
            FinancialMetric(
                name="Net Profit",
                value=500.0,
                citation=Citation(page_number=1, exact_quote="Net Profit reached $500.00 million.")
            )
        ],
        reported_total=500.0
    )

    res = grounder.verify_grounding(report, SOURCE_DOC)
    assert res.passed is False
    assert "Hallucinated citation" in res.errors[0]

def test_catches_number_mismatch_in_real_quote():
    grounder = CitationGrounder()
    # Quote real hai, par LLM ne 1250 ki jagah 1520 (digit swap) nikaal diya
    report = FinancialReportExtraction(
        entity_name="Acme Corp",
        metrics=[
            FinancialMetric(
                name="Total Revenue",
                value=1520.0,
                citation=Citation(page_number=1, exact_quote="Total Revenue was $1,250.00 million.")
            )
        ],
        reported_total=1520.0
    )

    res = grounder.verify_grounding(report, SOURCE_DOC)
    assert res.passed is False
    assert "Number mismatch" in res.errors[0]