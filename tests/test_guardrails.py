import pytest
from harness.guardrails import ExecutionGuardrail, GuardrailViolation

def dummy_payout(amount: float, vendor: str):
    return {"status": "paid", "amount": amount, "vendor": vendor}

def test_blocks_duplicate_payout():
    guard = ExecutionGuardrail(allowed_tools={"trigger_payout"})
    payload = {
        "tool_name": "trigger_payout",
        "arguments": {"amount": 5000.0, "vendor": "Acme Corp"},
        "idempotency_key": "inv_101"
    }
    
    # Pehli baar pass hoga
    res = guard.validate_and_run_tool(payload, dummy_payout)
    assert res["status"] == "paid"

    # Doosri baar same key par block hona chahiye
    with pytest.raises(GuardrailViolation, match="Duplicate action blocked"):
        guard.validate_and_run_tool(payload, dummy_payout)

def test_circuit_breaker_trips():
    guard = ExecutionGuardrail(allowed_tools={"trigger_payout"}, max_retries=2)
    bad_payload = {"tool_name": "delete_database", "arguments": {}}

    for _ in range(2):
        with pytest.raises(GuardrailViolation, match="Unauthorized tool call"):
            guard.validate_and_run_tool(bad_payload, dummy_payout)

    # 3rd attempt par circuit breaker trip hona chahiye
    with pytest.raises(GuardrailViolation, match="Circuit breaker tripped"):
        guard.validate_and_run_tool(bad_payload, dummy_payout)