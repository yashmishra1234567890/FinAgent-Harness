import os
import json
import time
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types, errors
from harness.schemas import FinancialReportExtraction
from harness.verifier import FinancialVerifier
from harness.grounding import CitationGrounder

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


# Gemini API response_schema does not support Pydantic's extra="forbid" (additionalProperties: false).
# Use a lightweight transport schema for the API call, then validate strictly with FinancialReportExtraction.
class _GeminiCitation(BaseModel):
    page_number: int
    exact_quote: str


class _GeminiMetric(BaseModel):
    name: str
    value: float
    currency: str = "USD"
    citation: _GeminiCitation


class _GeminiReportSchema(BaseModel):
    entity_name: str
    metrics: List[_GeminiMetric]
    reported_total: float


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


def call_gemini(prompt: str, api_retries: int = 7) -> tuple[FinancialReportExtraction, float]:
    for i in range(api_retries):
        try:
            t0 = time.perf_counter()
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_GeminiReportSchema,
                    temperature=0.0,
                ),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return FinancialReportExtraction(**json.loads(response.text)), elapsed_ms
        except errors.APIError as e:
            if e.code in (429, 503) and i < api_retries - 1:
                wait = min(5 * (i + 1), 25)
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


def run_live_ab_eval(dataset_path: str, runs_per_case: int = 3, max_retries: int = 3):
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    verifier = FinancialVerifier()
    grounder = CitationGrounder()

    total_trials = len(cases) * runs_per_case
    raw_stats = {"correct": 0, "rejected": 0, "silent_fail": 0}
    harness_stats = {"correct": 0, "rejected": 0, "silent_fail": 0, "false_rejections": 0}

    raw_latencies = []
    harness_latencies = []
    extra_llm_calls = 0

    print(f"\nRunning Live A/B Eval on '{MODEL}' ({len(cases)} cases x {runs_per_case} runs = {total_trials} trials)...")
    print("=" * 112)
    print(f"{'CASE ID':<9} | {'SCENARIO':<28} | {'RAW CORRECT':<14} | {'HARNESS CORRECT':<16} | {'EXTRA CALLS':<12}")
    print("=" * 112)

    for case in cases:
        source_pages = {int(k): v for k, v in case["source_pages"].items()}
        expected = case["expected_total"]

        case_raw_ok = 0
        case_harness_ok = 0
        case_extra_calls = 0

        for _ in range(runs_per_case):
            # --- RUN 1: RAW LLM ---
            raw_report, raw_ms = call_gemini(build_prompt(case))
            raw_latencies.append(raw_ms)

            raw_is_ok = is_ground_truth_correct(raw_report, expected, source_pages, verifier, grounder)
            if raw_is_ok:
                raw_stats["correct"] += 1
                case_raw_ok += 1
            else:
                raw_stats["silent_fail"] += 1

            # --- RUN 2: LLM + HARNESS ---
            feedback = ""
            accepted_report = None
            h_total_ms = raw_ms

            for attempt in range(1, max_retries + 1):
                if attempt == 1:
                    report = raw_report
                else:
                    extra_llm_calls += 1
                    case_extra_calls += 1
                    report, retry_ms = call_gemini(build_prompt(case, feedback))
                    h_total_ms += retry_ms

                t_check = time.perf_counter()
                v_res = verifier.verify_report(report)
                g_res = grounder.verify_grounding(report, source_pages)
                h_total_ms += (time.perf_counter() - t_check) * 1000

                errors_list = v_res.errors + g_res.errors
                if not errors_list:
                    accepted_report = report
                    break
                feedback = "\n".join(errors_list)

            harness_latencies.append(h_total_ms)

            if accepted_report is None:
                harness_stats["rejected"] += 1
                if raw_is_ok:
                    harness_stats["false_rejections"] += 1
            elif abs(accepted_report.reported_total - expected) <= 0.01:
                harness_stats["correct"] += 1
                case_harness_ok += 1
            else:
                harness_stats["silent_fail"] += 1

            time.sleep(2)  # Rate-limit safety

        print(
            f"{case['id']:<9} | {case['name']:<28} | "
            f"{case_raw_ok}/{runs_per_case:<12} | {case_harness_ok}/{runs_per_case:<14} | {case_extra_calls:<12}"
        )

    avg_raw_ms = sum(raw_latencies) / len(raw_latencies)
    avg_harness_ms = sum(harness_latencies) / len(harness_latencies)

    print("=" * 112)
    print(f"A/B SUMMARY (Model: {MODEL}, {len(cases)} cases x {runs_per_case} runs = {total_trials} trials):")
    print(f"  RAW LLM       -> Correct: {raw_stats['correct']}/{total_trials} | Safely Rejected: 0/{total_trials} | Silent Failures: {raw_stats['silent_fail']}/{total_trials}")
    print(f"  LLM + HARNESS -> Correct: {harness_stats['correct']}/{total_trials} | Safely Rejected: {harness_stats['rejected']}/{total_trials} | Silent Failures: {harness_stats['silent_fail']}/{total_trials} | False Rejections: {harness_stats['false_rejections']}/{total_trials}")
    print(f"  OVERHEAD      -> Avg Raw Latency: {avg_raw_ms:.0f} ms | Avg Harness Latency: {avg_harness_ms:.0f} ms | Extra LLM Calls: {extra_llm_calls} (across {total_trials} trials)")
    print("=" * 112 + "\n")


if __name__ == "__main__":
    run_live_ab_eval("benchmarks/elimentary/live_cases.json", runs_per_case=3)