import threading
import time
import pytest
from harness.guardrails import ExecutionGuardrail, GuardrailViolation


def dummy_payout(amount: float, vendor: str):
    return {"status": "paid", "amount": amount, "vendor": vendor}


def test_blocks_duplicate_payout():
    guard = ExecutionGuardrail(allowed_tools={"trigger_payout"})
    payload = {
        "tool_name": "trigger_payout",
        "arguments": {"amount": 5000.0, "vendor": "Acme Corp"},
        "idempotency_key": "inv_101",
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


def test_strict_schema_rejects_extra_fields_and_type_coercion():
    guard = ExecutionGuardrail(allowed_tools={"trigger_payout"})

    # String amount (type coercion) block hona chahiye
    bad_type = {
        "tool_name": "trigger_payout",
        "arguments": {"amount": "5000.0", "vendor": "Acme Corp"},
        "idempotency_key": "inv_strict_1",
    }
    with pytest.raises(GuardrailViolation):
        guard.validate_and_run_tool(bad_type, dummy_payout)

    # Extra unknown field block hona chahiye
    extra_field = {
        "tool_name": "trigger_payout",
        "arguments": {"amount": 5000.0, "vendor": "Acme Corp", "hack": True},
        "idempotency_key": "inv_strict_2",
    }
    with pytest.raises(GuardrailViolation):
        guard.validate_and_run_tool(extra_field, dummy_payout)


def test_timeout_marks_uncertain_and_blocks_blind_retry():
    guard = ExecutionGuardrail(allowed_tools={"trigger_payout"})
    payload = {
        "tool_name": "trigger_payout",
        "arguments": {"amount": 2500.0, "vendor": "Acme Corp"},
        "idempotency_key": "inv_timeout_1",
    }

    def flaky_payout(**kw):
        raise TimeoutError("Bank API timed out after debit")

    with pytest.raises(GuardrailViolation, match="Uncertain tool outcome"):
        guard.validate_and_run_tool(payload, flaky_payout)

    assert guard.store.get_status("inv_timeout_1") == "UNCERTAIN"

    # Blind retry block hona chahiye
    with pytest.raises(GuardrailViolation, match="UNCERTAIN"):
        guard.validate_and_run_tool(payload, dummy_payout)


def test_concurrent_duplicate_payout_blocked():
    guard = ExecutionGuardrail(allowed_tools={"trigger_payout"})
    payload = {
        "tool_name": "trigger_payout",
        "arguments": {"amount": 1000.0, "vendor": "Acme Corp"},
        "idempotency_key": "inv_concurrent_1",
    }
    results = []
    errors = []

    def slow_payout(**kw):
        time.sleep(0.1)
        return dummy_payout(**kw)

    def worker():
        try:
            results.append(guard.validate_and_run_tool(payload, slow_payout))
        except GuardrailViolation as e:
            errors.append(str(e))

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert len(results) == 1
    assert len(errors) == 1