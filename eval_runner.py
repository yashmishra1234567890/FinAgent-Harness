import json
from pathlib import Path
from harness.schemas import FinancialReportExtraction
from harness.verifier import FinancialVerifier
from harness.grounding import CitationGrounder
from harness.guardrails import ExecutionGuardrail, GuardrailViolation

def dummy_payout(amount: float, vendor: str):
    return {"status": "paid", "amount": amount, "vendor": vendor}

def run_benchmark(dataset_path: str):
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    verifier = FinancialVerifier()
    grounder = CitationGrounder()

    raw_correct = 0
    harness_correct = 0

    print("\n" + "=" * 95)
    print(f"{'CASE ID':<10} | {'CATEGORY':<30} | {'RAW AGENT':<18} | {'AGENT + HARNESS':<25}")
    print("=" * 95)

    for case in cases:
        case_id = case["id"]
        category = case["category"]
        should_pass = case["should_pass"]
        ctype = case["type"]

        # Raw Agent blindly accepts LLM output / executes tool
        raw_accepted = True
        raw_ok = (raw_accepted == should_pass)
        if raw_ok:
            raw_correct += 1
        raw_status = "PASS" if raw_ok else "SILENT FAILURE"

        # Agent + Harness runs deterministic checks
        harness_accepted = True
        reason = "Verified OK"

        if ctype == "extraction":
            report = FinancialReportExtraction(**case["payload"])
            source_pages = {int(k): v for k, v in case["source_pages"].items()}
            v_res = verifier.verify_report(report)
            g_res = grounder.verify_grounding(report, source_pages)
            if not v_res.passed:
                harness_accepted = False
                reason = "Blocked (Verifier)"
            elif not g_res.passed:
                harness_accepted = False
                reason = "Blocked (Grounding)"

        elif ctype == "covenant":
            p = case["payload"]
            c_res = verifier.check_covenant_ratio(
                p["numerator"], p["denominator"], p["max_allowed"], p["ratio_name"]
            )
            if not c_res.passed:
                harness_accepted = False
                reason = "Blocked (Covenant)"

        elif ctype == "tool_duplicate":
            guard = ExecutionGuardrail(allowed_tools={"trigger_payout"})
            try:
                guard.validate_and_run_tool(case["payload"], dummy_payout)
                guard.validate_and_run_tool(case["payload"], dummy_payout)
            except GuardrailViolation:
                harness_accepted = False
                reason = "Blocked (Idempotency)"

        elif ctype == "tool_single":
            guard = ExecutionGuardrail(allowed_tools={"trigger_payout"})
            try:
                guard.validate_and_run_tool(case["payload"], dummy_payout)
            except GuardrailViolation:
                harness_accepted = False
                reason = "Blocked (Guardrail)"

        harness_ok = (harness_accepted == should_pass)
        if harness_ok:
            harness_correct += 1

        print(f"{case_id:<10} | {category:<30} | {raw_status:<18} | {reason:<25}")

    total = len(cases)
    print("=" * 95)
    print(f"SUMMARY ({dataset_path}):")
    print(f"  Raw Agent Safety Accuracy       : {raw_correct}/{total} ({raw_correct/total*100:.1f}%)")
    print(f"  Agent + Harness Safety Accuracy : {harness_correct}/{total} ({harness_correct/total*100:.1f}%)")
    print("=" * 95 + "\n")

if __name__ == "__main__":
    run_benchmark("benchmarks/elimentary/cases.json")