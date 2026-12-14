import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from harness.schemas import FinancialReportExtraction
from harness.verifier import FinancialVerifier
from harness.grounding import CitationGrounder

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


def build_prompt(case: dict, feedback: str = "") -> str:
    pages_text = "\n\n".join(
        f"--- Page {p} ---\n{text}" for p, text in case["source_pages"].items()
    )
    prompt = (
        f"{case['instruction']}\n"
        "For every metric, include the exact verbatim quote from the source page.\n\n"
        f"{pages_text}"
    )
    if feedback:
        prompt += f"\n\nFIX THESE VERIFICATION ERRORS FROM YOUR PREVIOUS ATTEMPT:\n{feedback}"
    return prompt


def call_gemini(prompt: str, api_retries: int = 7) -> FinancialReportExtraction:
    for i in range(api_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=FinancialReportExtraction,
                    temperature=0.0,
                ),
            )
            return FinancialReportExtraction(**json.loads(response.text))
        except errors.APIError as e:
            if e.code in (429, 503) and i < api_retries - 1:
                wait = 2 ** (i + 1)
                print(f"  [API {e.code} busy, retrying in {wait}s...]")
                time.sleep(wait)
            else:
                raise


def is_ground_truth_correct(
    report: FinancialReportExtraction,
    expected_total: float,
    source_pages: dict,
    verifier: FinancialVerifier,
    grounder: CitationGrounder,
) -> bool:
    total_ok = abs(report.reported_total - expected_total) <= 0.01
    v_ok = verifier.verify_report(report).passed
    g_ok = grounder.verify_grounding(report, source_pages).passed
    return total_ok and v_ok and g_ok


def run_live_ab_eval(dataset_path: str, max_retries: int = 3):
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    verifier = FinancialVerifier()
    grounder = CitationGrounder()

    raw_stats = {"correct": 0, "rejected": 0, "silent_fail": 0}
    harness_stats = {"correct": 0, "rejected": 0, "silent_fail": 0}

    print(f"\nRunning Live A/B Eval on {MODEL} ({len(cases)} cases)...")
    print("=" * 105)
    print(f"{'CASE ID':<9} | {'SCENARIO':<28} | {'RAW LLM':<24} | {'LLM + HARNESS':<30}")
    print("=" * 105)

    for case in cases:
        source_pages = {int(k): v for k, v in case["source_pages"].items()}
        expected = case["expected_total"]

        # --- RUN 1: RAW LLM (Single pass, no harness) ---
        raw_report = call_gemini(build_prompt(case))
        if is_ground_truth_correct(raw_report, expected, source_pages, verifier, grounder):
            raw_stats["correct"] += 1
            raw_label = "CORRECT"
        else:
            raw_stats["silent_fail"] += 1
            raw_label = f"SILENT FAIL ({raw_report.reported_total})"

        # --- RUN 2: LLM + HARNESS (Verifier + Grounding + Auto-Retry) ---
        feedback = ""
        accepted_report = None
        attempts_used = 0

        for attempt in range(1, max_retries + 1):
            attempts_used = attempt
            report = raw_report if attempt == 1 else call_gemini(build_prompt(case, feedback))
            v_res = verifier.verify_report(report)
            g_res = grounder.verify_grounding(report, source_pages)
            errors_list = v_res.errors + g_res.errors

            if not errors_list:
                accepted_report = report
                break
            feedback = "\n".join(errors_list)

        if accepted_report is None:
            harness_stats["rejected"] += 1
            harness_label = f"SAFELY REJECTED ({attempts_used} tries)"
        elif abs(accepted_report.reported_total - expected) <= 0.01:
            harness_stats["correct"] += 1
            harness_label = f"CORRECT ({attempts_used} try)" if attempts_used == 1 else f"FIXED & CORRECT ({attempts_used} tries)"
        else:
            harness_stats["silent_fail"] += 1
            harness_label = f"SILENT FAIL ({accepted_report.reported_total})"

        print(f"{case['id']:<9} | {case['name']:<28} | {raw_label:<24} | {harness_label:<30}")
        time.sleep(3)  # Rate-limit safety

    n = len(cases)
    print("=" * 105)
    print(f"A/B SUMMARY ({MODEL}, n={n}, synthetic financial memos):")
    print(f"  RAW LLM       -> Correct: {raw_stats['correct']}/{n} | Safely Rejected: {raw_stats['rejected']}/{n} | Silent Failures: {raw_stats['silent_fail']}/{n}")
    print(f"  LLM + HARNESS -> Correct: {harness_stats['correct']}/{n} | Safely Rejected: {harness_stats['rejected']}/{n} | Silent Failures: {harness_stats['silent_fail']}/{n}")
    print("=" * 105 + "\n")


if __name__ == "__main__":
    run_live_ab_eval("benchmarks/elimentary/live_cases.json")