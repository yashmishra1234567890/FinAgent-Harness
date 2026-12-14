import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from harness.schemas import FinancialReportExtraction
from harness.verifier import FinancialVerifier
from harness.grounding import CitationGrounder

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Tricky real-world financial memo (Mixed currencies + misleading summary total)
SOURCE_PAGES = {
    1: (
        "ACME LOGISTICS - Q3 EXPENSE MEMO\n"
        "1. US Cloud Infrastructure: $1,250.00 USD\n"
        "2. US AI API Usage: $850.00 USD\n"
        "3. EU Compliance Audit: 400.00 EUR (Do not sum with USD)\n"
        "Note: Preliminary draft mistakenly listed total USD spend as $2,500.00."
    )
}

def run_live_agent_with_harness(max_retries: int = 3):
    verifier = FinancialVerifier()
    grounder = CitationGrounder()

    base_prompt = (
        "Extract ONLY the USD expenses for Acme Logistics from Page 1 and compute the accurate reported_total. "
        "For every metric, provide the exact verbatim quote from Page 1.\n\n"
        f"Page 1:\n{SOURCE_PAGES[1]}"
    )

    feedback = ""
    for attempt in range(1, max_retries + 1):
        print(f"\n--- Attempt {attempt} (Live Gemini API Call) ---")
        prompt = base_prompt + (f"\n\nFIX THESE ERRORS FROM YOUR PREVIOUS OUTPUT:\n{feedback}" if feedback else "")

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=FinancialReportExtraction,
                temperature=0.0,
            ),
        )

        raw_data = json.loads(response.text)
        report = FinancialReportExtraction(**raw_data)
        print(f"LLM Extracted Total: {report.reported_total} | Metrics: {len(report.metrics)}")

        # Run Deterministic Harness Checks
        v_res = verifier.verify_report(report)
        g_res = grounder.verify_grounding(report, SOURCE_PAGES)

        all_errors = v_res.errors + g_res.errors
        if not all_errors:
            print("HARNESS PASSED: 100% Reconciled & Grounded!")
            print(json.dumps(raw_data, indent=2))
            return report

        print("HARNESS BLOCKED OUTPUT. Errors caught:")
        for err in all_errors:
            print(f"  - {err}")
        feedback = "\n".join(all_errors)

    print("\nCIRCUIT BREAKER: Agent failed to produce a verified output within max retries.")

if __name__ == "__main__":
    run_live_agent_with_harness()