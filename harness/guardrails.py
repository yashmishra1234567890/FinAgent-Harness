import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Optional, Set, Type
from pydantic import BaseModel, ValidationError
from harness.schemas import TOOL_ARG_SCHEMAS, ToolCall


class GuardrailViolation(Exception):
    """Jab agent koi execution rule tode."""
    pass


class SQLiteIdempotencyStore:
    """Atomic, persistent idempotency store with PENDING/SUCCEEDED/FAILED/UNCERTAIN states."""

    def __init__(self, db_path: str = "idempotency.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                key TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def reserve(self, key: str) -> None:
        """Atomically reserve key as PENDING before tool execution."""
        now = time.time()
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO idempotency_keys (key, status, updated_at) VALUES (?, 'PENDING', ?)",
                    (key, now),
                )
                self._conn.commit()
                return
            except sqlite3.IntegrityError:
                row = self._conn.execute(
                    "SELECT status FROM idempotency_keys WHERE key = ?", (key,)
                ).fetchone()
                status = row[0] if row else "UNKNOWN"

                if status == "FAILED":
                    # Previous attempt failed deterministically; allow safe retry
                    cur = self._conn.execute(
                        "UPDATE idempotency_keys SET status = 'PENDING', updated_at = ? "
                        "WHERE key = ? AND status = 'FAILED'",
                        (now, key),
                    )
                    self._conn.commit()
                    if cur.rowcount == 1:
                        return

                if status == "PENDING":
                    raise GuardrailViolation(
                        f"Concurrent action blocked: key '{key}' is already PENDING."
                    )
                if status == "UNCERTAIN":
                    raise GuardrailViolation(
                        f"Retry blocked: key '{key}' is in UNCERTAIN state (timeout/network error). Manual check required."
                    )
                raise GuardrailViolation(
                    f"Duplicate action blocked: key '{key}' already {status}."
                )

    def set_status(self, key: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE idempotency_keys SET status = ?, updated_at = ? WHERE key = ?",
                (status, time.time(), key),
            )
            self._conn.commit()

    def get_status(self, key: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM idempotency_keys WHERE key = ?", (key,)
            ).fetchone()
            return row[0] if row else None


class ExecutionGuardrail:
    def __init__(
        self,
        allowed_tools: Set[str],
        max_retries: int = 3,
        db_path: str = ":memory:",
        tool_schemas: Optional[Dict[str, Type[BaseModel]]] = None,
    ):
        self.allowed_tools = allowed_tools
        self.max_retries = max_retries
        self.store = SQLiteIdempotencyStore(db_path=db_path)
        self.tool_schemas = {**TOOL_ARG_SCHEMAS, **(tool_schemas or {})}
        self.failure_count: int = 0

    def validate_and_run_tool(self, raw_payload: Dict[str, Any], tool_fn: Callable) -> Any:
        # 1. Circuit Breaker Check
        if self.failure_count >= self.max_retries:
            raise GuardrailViolation(
                f"Circuit breaker tripped: Max retries ({self.max_retries}) exceeded."
            )

        # 2. Strict Outer ToolCall Schema Validation
        try:
            call = ToolCall(**raw_payload)
        except ValidationError as e:
            self.failure_count += 1
            raise GuardrailViolation(f"Invalid tool schema: {e}")

        # 3. Tool Allowlist Check
        if call.tool_name not in self.allowed_tools:
            self.failure_count += 1
            raise GuardrailViolation(f"Unauthorized tool call: '{call.tool_name}'")

        # 4. Strict Per-Tool Argument Validation
        arg_schema = self.tool_schemas.get(call.tool_name)
        if arg_schema is None:
            self.failure_count += 1
            raise GuardrailViolation(
                f"No strict argument schema registered for tool: '{call.tool_name}'"
            )
        try:
            validated_args = arg_schema(**call.arguments).model_dump(exclude_unset=True)
        except ValidationError as e:
            self.failure_count += 1
            raise GuardrailViolation(f"Invalid arguments for '{call.tool_name}': {e}")

        # 5. Atomic Pre-Execution Idempotency Reservation
        if call.idempotency_key:
            self.store.reserve(call.idempotency_key)

        # 6. Execute Tool with Explicit Outcome State Handling
        try:
            result = tool_fn(**validated_args)
            if call.idempotency_key:
                self.store.set_status(call.idempotency_key, "SUCCEEDED")
            self.failure_count = 0
            return result
        except (TimeoutError, ConnectionError) as e:
            if call.idempotency_key:
                self.store.set_status(call.idempotency_key, "UNCERTAIN")
            self.failure_count += 1
            raise GuardrailViolation(
                f"Uncertain tool outcome (network/timeout): {str(e)}"
            )
        except Exception as e:
            if call.idempotency_key:
                self.store.set_status(call.idempotency_key, "FAILED")
            self.failure_count += 1
            raise GuardrailViolation(f"Tool execution failed: {str(e)}")