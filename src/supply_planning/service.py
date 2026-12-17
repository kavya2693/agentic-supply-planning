"""Start, pause, resume and record planning cycles. Shared by the CLI and the dashboard.

State is checkpointed in SQLite under the run id, so a cycle waiting for planner approval
survives the process: it can be resumed later from the CLI or the dashboard. Each run writes
a versioned record to outputs/<domain>/runs/<run_id>/."""

import hashlib
import json
import sqlite3
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import config
from .data import data_dir
from .graph import build_graph
from .integrations import build_outbox, write_jsonl


def open_graph(db_path: Path | None = None):
    path = Path(db_path or config.CHECKPOINT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    return build_graph(SqliteSaver(sqlite3.connect(path, check_same_thread=False)))


def new_run_id(domain: str) -> str:
    return f"{domain}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def _cfg(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def start_cycle(
    domain: str,
    interactive: bool = False,
    refresh: bool = False,
    investigator: str = "auto",
    graph=None,
    run_id: str | None = None,
) -> tuple[str, dict]:
    graph = graph or open_graph()
    run_id = run_id or new_run_id(domain)
    state = graph.invoke(
        {
            "domain": domain,
            "run_id": run_id,
            "refresh": refresh,
            "interactive": interactive,
            "investigator": investigator,
        },
        _cfg(run_id),
    )
    return run_id, state


def resume_cycle(run_id: str, answers: dict, graph=None) -> dict:
    return (graph or open_graph()).invoke(Command(resume=answers), _cfg(run_id))


def pending_approval(state: dict) -> dict | None:
    interrupts = state.get("__interrupt__") or []
    return interrupts[0].value if interrupts else None


def load_state(run_id: str, graph=None) -> dict:
    snapshot = (graph or open_graph()).get_state(_cfg(run_id))
    values = dict(snapshot.values)
    interrupts = [i for t in snapshot.tasks for i in t.interrupts]
    if interrupts:
        values["__interrupt__"] = interrupts
    return values


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _fingerprint(domain: str) -> dict:
    d = data_dir(domain)
    return {
        name: hashlib.sha256((d / name).read_bytes()).hexdigest()[:12]
        for name in ("skus.csv", "inventory.csv", "forecast.csv", "suppliers.csv", "dc2_stock.csv")
        if (d / name).exists()
    }


def run_dir(domain: str, run_id: str) -> Path:
    return config.OUT / domain / "runs" / run_id


def list_runs(domain: str) -> list[dict]:
    root = config.OUT / domain / "runs"
    manifests = [json.loads(p.read_text()) for p in root.glob("*/manifest.json")] if root.exists() else []
    return sorted(manifests, key=lambda m: m["created"], reverse=True)


def save_run(run_id: str, state: dict) -> Path:
    domain = state.get("domain", config.DEFAULT_DOMAIN)
    out = run_dir(domain, run_id)
    out.mkdir(parents=True, exist_ok=True)
    waiting = pending_approval(state)
    pd.DataFrame(state["health"]).to_csv(out / "inventory_health.csv", index=False)
    pos = pd.DataFrame(state.get("pos") or [])
    if len(pos):
        pos.to_csv(out / "purchase_orders.csv", index=False)
    if waiting:
        pd.DataFrame(waiting["pending"]).to_csv(out / "approval_queue.csv", index=False)
    elif len(pos):
        pos[pos.decision == "pending"].to_csv(out / "approval_queue.csv", index=False)
    (out / "exceptions.json").write_text(json.dumps(state.get("exceptions") or [], indent=2, default=str))
    write_jsonl(out / "audit_log.jsonl", state.get("audit") or [])
    write_jsonl(out / "trace.jsonl", state.get("trace") or [])
    write_jsonl(out / "llm_usage.jsonl", state.get("llm_usage") or [])
    if not waiting:
        write_jsonl(out / "decision_log.jsonl", state.get("decisions") or [])
        write_jsonl(
            out / "outbox.jsonl",
            build_outbox(run_id, state.get("pos") or [], state.get("notifications") or []),
        )
        (out / "run_report.md").write_text(render_report(state))
    manifest = {
        "run_id": run_id,
        "domain": domain,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": "awaiting_approval" if waiting else "complete",
        "git_commit": _git_commit(),
        "data": _fingerprint(domain),
        "policy": {
            "auto_approve_limit": config.AUTO_APPROVE_LIMIT[domain],
            "transfer_auto_limit": config.TRANSFER_AUTO_LIMIT[domain],
            "budget_weeks": config.BUDGET_WEEKS,
            "review_weeks": config.REVIEW_WEEKS,
            "max_exceptions": config.MAX_EXCEPTIONS,
        },
        "metrics": state.get("metrics"),
        "kpis": state.get("kpis"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (config.OUT / domain / "LATEST").write_text(run_id + "\n")
    return out


def render_report(s: dict) -> str:
    m, k, pos = s["metrics"], s["kpis"], pd.DataFrame(s.get("pos") or [])
    lines = [
        f"# Planning cycle report: {s.get('run_id', '')}",
        "",
        f"**Forecast:** {m['skus']} SKUs, 12-week backtest WAPE {m['wape_model_p50']:.1%} "
        f"(seasonal naive {m['wape_seasonal_naive']:.1%}, 4-week average {m['wape_moving_avg_4wk']:.1%}); "
        f"P90 covers {m['p90_coverage']:.0%} of actual weeks.",
        "",
        "**Stock status:** "
        + ", ".join(f"{k_}: {v}" for k_, v in pd.DataFrame(s["health"]).status.value_counts().items()),
        "",
    ]
    if len(pos):
        lines += [
            "**Purchase orders:** " + ", ".join(f"{k_}: {v}" for k_, v in pos.route.value_counts().items()),
            f"Approved value {k['approved_po_value']:,} · pending approval {k['pending_po_value']:,}",
            "",
        ]
    fill = f"projected fill rate over the protection window {k['fill_rate_no_action']:.1%} with no new orders"
    if "fill_rate_with_approved" in k:
        fill += (
            f", {k['fill_rate_with_approved']:.1%} with approved orders, "
            f"{k['fill_rate_if_pending_approved']:.1%} if the planner approves the queue"
        )
    kpi = (
        f"{fill}; forecast bias {m.get('bias_p50', 0):+.1%}; "
        f"{k['skus_at_stockout_risk']} SKUs at stock-out risk; stock value {k['stock_value']:,}, "
        f"DIO {k['dio_days']} days, excess stock {k['excess_stock_value']:,}"
    )
    if "touchless_po_rate" in k:
        kpi += f"; touchless POs {k['touchless_po_rate']:.0%}"
        kpi += f"; budget used {k['budget_used']:.0%} of {k['budget']:,}"
    lines += [
        f"**Domain:** {s.get('domain', config.DEFAULT_DOMAIN)}",
        "",
        f"**Supply-chain KPIs:** {kpi}",
        "",
    ]
    excs = s.get("exceptions") or []
    if excs:
        lines += [
            "## Exceptions",
            "",
            "| Exception | SKU | Investigator | Resolution | Policy | Decision | Units protected |",
        ]
        lines += ["|---|---|---|---|---|---|---|"]
        for e in excs:
            lines.append(
                f"| {e['exception_id']} | {e['sku']} | {e['investigator']} | {e['recommendation']['action']} "
                f"| {e['policy']['outcome']} | {e['decision']} | {e['policy']['units_protected']:,.0f} |"
            )
        lines.append("")
    usage = k.get("llm") or {}
    if usage.get("calls"):
        lines += [
            f"**Model usage:** {usage['calls']} calls, {usage['input_tokens']:,} input and "
            f"{usage['output_tokens']:,} output tokens, {usage['latency_ms'] / 1000:.1f}s, "
            f"${usage['cost_usd']:.4f}",
            "",
        ]
    lines += [
        "## Briefing",
        s["briefing"],
        "",
        f"Audit trail: {len(s['audit'])} entries; "
        f"decisions: {len(s.get('decisions') or [])} in decision_log.jsonl",
    ]
    return "\n".join(lines)
