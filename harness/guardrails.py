from typing import Callable, Set, Any, Dict
from pydantic import ValidationError
from harness.schemas import ToolCall

class GuardrailViolation(Exception):
    """Jab agent koi execution rule tode."""
    pass

class ExecutionGuardrail:
    def __init__(self, allowed_tools: Set[str], max_retries: int = 3):
        self.allowed_tools = allowed_tools
        self.max_retries = max_retries
        self.executed_keys: Set[str] = set()
        self.failure_count: int = 0

    def validate_and_run_tool(self, raw_payload: Dict[str, Any], tool_fn: Callable) -> Any:
        # 1. Circuit Breaker Check
        if self.failure_count >= self.max_retries:
            raise GuardrailViolation(
                f"Circuit breaker tripped: Max retries ({self.max_retries}) exceeded."
            )

        # 2. Strict Schema Validation
        try:
            call = ToolCall(**raw_payload)
        except ValidationError as e:
            self.failure_count += 1
            raise GuardrailViolation(f"Invalid tool schema: {e}")

        # 3. Tool Allowlist Check
        if call.tool_name not in self.allowed_tools:
            self.failure_count += 1
            raise GuardrailViolation(f"Unauthorized tool call: '{call.tool_name}'")

        # 4. Idempotency Check (Duplicate payout/action protection)
        if call.idempotency_key and call.idempotency_key in self.executed_keys:
            raise GuardrailViolation(
                f"Duplicate action blocked for key: '{call.idempotency_key}'"
            )

        # Execute tool safely
        try:
            result = tool_fn(**call.arguments)
            if call.idempotency_key:
                self.executed_keys.add(call.idempotency_key)
            self.failure_count = 0  # Success par counter reset
            return result
        except Exception as e:
            self.failure_count += 1
            raise GuardrailViolation(f"Tool execution failed: {str(e)}")