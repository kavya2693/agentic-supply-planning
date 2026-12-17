"""Outbound messages for a finished cycle: approved purchase orders to the ERP and
notifications by email. Both transports are mocks that record what would be sent and its
delivery status; a real deployment replaces `MockTransport.deliver` with the ERP or mail API
call and keeps the outbox record."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

RECIPIENTS = {
    "Procurement": "procurement@example.com",
    "Planner": "planning@example.com",
    "Finance": "finance@example.com",
    "Sales & ops": "sales-ops@example.com",
}


@dataclass
class MockTransport:
    """Deterministic failures (by message id hash) let retry handling be exercised in tests."""

    channel: str
    fail_rate: float = 0.0
    max_attempts: int = 3

    def _fails(self, message_id: str, attempt: int) -> bool:
        digest = hashlib.sha256(f"{message_id}:{attempt}".encode()).digest()
        return digest[0] / 255 < self.fail_rate

    def deliver(self, message_id: str) -> tuple[str, int]:
        for attempt in range(1, self.max_attempts + 1):
            if not self._fails(message_id, attempt):
                return ("accepted" if self.channel == "erp" else "delivered"), attempt
        return "failed", self.max_attempts


def build_outbox(run_id: str, pos: list[dict], notifications: list[str], erp=None, email=None) -> list[dict]:
    erp = erp or MockTransport("erp")
    email = email or MockTransport("email")
    ts = datetime.now(UTC).isoformat(timespec="seconds")
    out = []
    for po in pos:
        if po.get("decision") != "approved":
            continue
        mid = f"{run_id}:{po['po_id']}"
        status, attempts = erp.deliver(mid)
        out.append(
            {
                "message_id": mid,
                "channel": "erp",
                "operation": "create_purchase_order",
                "payload": {k: po[k] for k in ("po_id", "sku", "source", "qty", "unit_cost", "value")},
                "status": status,
                "attempts": attempts,
                "erp_reference": f"ERP-{hashlib.sha256(mid.encode()).hexdigest()[:8].upper()}"
                if status == "accepted"
                else None,
                "ts": ts,
            }
        )
    for i, note in enumerate(notifications):
        team = note.split(":", 1)[0]
        mid = f"{run_id}:notice-{i + 1}"
        status, attempts = email.deliver(mid)
        out.append(
            {
                "message_id": mid,
                "channel": "email",
                "operation": "send",
                "payload": {"to": RECIPIENTS.get(team, "planning@example.com"), "body": note},
                "status": status,
                "attempts": attempts,
                "ts": ts,
            }
        )
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
