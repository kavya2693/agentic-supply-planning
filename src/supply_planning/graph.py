"""The planning workflow: a supervisor and five agents in LangGraph.

    supervisor ─► demand_agent ─► inventory_agent ─► po_agent (only if something needs ordering)
               ─► investigation_agent (only if a SKU is critical)
               ─► workflow_agent ─► [planner approval interrupt] ─► END

Every agent returns to the supervisor, which picks the next step from shared state. Each
step appends to the audit trail and records a trace span, so every decision can be traced
back to the forecast, stock position and policy that produced it."""

import json
import operator
import re
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from . import tools
from .config import AUTO_APPROVE_LIMIT, DEFAULT_DOMAIN, TRANSFER_AUTO_LIMIT
from .data import load
from .exceptions import ExceptionContext, detect_exceptions
from .forecast import load_forecast
from .investigator import investigate
from .llm import SpendLimit, get_llm, summarise_usage, usage_record
from .network import load_network


class State(TypedDict, total=False):
    domain: str
    run_id: str
    refresh: bool
    interactive: bool
    investigator: str  # "auto" uses a model when one is configured; "rules" makes no model calls
    done: Annotated[list[str], operator.add]
    audit: Annotated[list[dict], operator.add]
    trace: Annotated[list[dict], operator.add]
    llm_usage: Annotated[list[dict], operator.add]
    metrics: dict
    health: list[dict]  # records, so the checkpointer can persist state
    pos: list[dict]
    budget: float
    exceptions: list[dict]
    decisions: list[dict]
    kpis: dict
    notifications: list[str]
    briefing: str
    next: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _log(agent, action, **detail):
    return [{"ts": _now(), "agent": agent, "action": action, **detail}]


def _domain(state: State) -> str:
    return state.get("domain") or DEFAULT_DOMAIN


def _data(state: State):
    return load(_domain(state))


def _forecast(state: State, skus, sales, refresh=False):
    return load_forecast(skus, sales, _domain(state), refresh=refresh)


def supervisor(state: State) -> dict:
    done = set(state.get("done", []))
    critical = any(h["status"] == "critical" for h in state.get("health", []))
    if "demand" not in done:
        nxt = "demand_agent"
    elif "inventory" not in done:
        nxt = "inventory_agent"
    elif "po" not in done and any(h["status"] in ("critical", "reorder") for h in state["health"]):
        nxt = "po_agent"
    elif "investigation" not in done and critical:
        nxt = "investigation_agent"
    elif "workflow" not in done:
        nxt = "workflow_agent"
    else:
        nxt = END
    return {"next": nxt, "audit": _log("supervisor", "route", to=str(nxt))}


def demand_agent(state: State) -> dict:
    skus, sales, _ = _data(state)
    _, metrics = _forecast(state, skus, sales, refresh=state.get("refresh", False))
    beats = metrics["wape_model_p50"] < metrics["wape_seasonal_naive"]
    return {
        "done": ["demand"],
        "metrics": metrics,
        "audit": _log(
            "demand_agent",
            "forecast",
            skus=metrics["skus"],
            wape=metrics["wape_model_p50"],
            beats_baseline=bool(beats),
        ),
    }


def inventory_agent(state: State) -> dict:
    skus, sales, inv = _data(state)
    fc, _ = _forecast(state, skus, sales)
    health = tools.inventory_health(skus, inv, fc)
    counts = health.status.value_counts().to_dict()
    return {
        "done": ["inventory"],
        "health": health.to_dict("records"),
        "audit": _log("inventory_agent", "classify_stock", **{k: int(v) for k, v in counts.items()}),
    }


def po_agent(state: State) -> dict:
    skus, sales, _ = _data(state)
    fc, _ = _forecast(state, skus, sales)
    budget = tools.cycle_budget(skus, fc)
    pos = tools.propose_purchase_orders(skus, pd.DataFrame(state["health"]), budget)
    return {
        "done": ["po"],
        "pos": pos.to_dict("records"),
        "budget": budget,
        "audit": _log(
            "po_agent",
            "propose_pos",
            count=len(pos),
            value=round(float(pos.value.sum())),
            deferred_over_budget=int((~pos.within_budget).sum()),
        ),
    }


def investigation_agent(state: State) -> dict:
    skus, sales, inv = _data(state)
    fc, _ = _forecast(state, skus, sales)
    suppliers, dc2 = load_network(skus, sales, _domain(state), refresh=state.get("refresh", False))
    pos = pd.DataFrame(state.get("pos") or [], columns=list(tools.PO_COLUMNS))
    ctx = ExceptionContext.build(
        _domain(state),
        skus,
        inv,
        pd.DataFrame(state["health"]),
        pos,
        state.get("budget", 0.0),
        suppliers,
        dc2,
        fc,
        sales,
        TRANSFER_AUTO_LIMIT[_domain(state)],
    )
    llm = None if state.get("investigator") == "rules" else get_llm()
    limit = SpendLimit()
    results = [investigate(exc, ctx, llm, limit) for exc in detect_exceptions(ctx)]
    audit = []
    for r in results:
        audit += _log(
            "investigation_agent",
            "resolve_exception",
            exception_id=r["exception_id"],
            sku=r["sku"],
            investigator=r["investigator"],
            tools=[c["tool"] for c in r["tool_calls"]],
            resolution=r["recommendation"]["action"],
            policy=r["policy"]["outcome"],
        )
    return {
        "done": ["investigation"],
        "exceptions": [{k: v for k, v in r.items() if k != "llm_usage"} for r in results],
        "llm_usage": [u for r in results for u in r["llm_usage"]],
        "audit": audit,
    }


def validate_decisions(answers: Any, allowed: set[str]) -> tuple[dict[str, bool], list[str]]:
    """Accept only {id: bool} for items awaiting a decision. Ids not in the queue, including
    budget-deferred or auto-approved orders, are refused rather than applied."""
    if not isinstance(answers, dict):
        return {}, [f"decisions must be a mapping of id to true/false, got {type(answers).__name__}"]
    clean, errors = {}, []
    for key, value in answers.items():
        if key not in allowed:
            errors.append(f"{key} is not awaiting a planner decision")
        elif not isinstance(value, bool):
            errors.append(f"{key}: decision must be true or false, got {value!r}")
        else:
            clean[key] = value
    return clean, errors


def _decision(item_id, kind, decision, by, value, route, reason=""):
    return {
        "id": item_id,
        "kind": kind,
        "decision": decision,
        "decided_by": by,
        "value": round(float(value), 2),
        "route": route,
        "reason": reason,
        "ts": _now(),
    }


def _deferral_targets(pos: pd.DataFrame, exc: dict) -> pd.DataFrame:
    """Routine orders an approved supplier resolution defers: only those still approved or
    pending, so a rejected order is not revived as a deferral."""
    rec = exc["recommendation"]
    if rec["action"] != "alternate_supplier" or not len(pos):
        return pos.iloc[0:0]
    return pos[pos.po_id.isin(rec["defer_po_ids"]) & pos.decision.isin(["approved", "pending"])]


def _apply_resolution(pos: pd.DataFrame, exc: dict, skus: pd.DataFrame, defer_ids) -> pd.DataFrame:
    """Turn an approved resolution into order changes: deferred routine orders and a new
    alternative-supplier order. Transfers move stock between warehouses and add no order."""
    rec, policy = exc["recommendation"], exc["policy"]
    # The route stays as policy assigned it, so routing KPIs describe the cycle as planned.
    pos.loc[pos.po_id.isin(list(defer_ids)), "decision"] = "deferred"
    if rec["action"] == "alternate_supplier":
        s = skus.set_index("sku").loc[exc["sku"]]
        row = {
            "po_id": f"{exc['exception_id']}-PO",
            "sku": exc["sku"],
            "family": s.family,
            "source": rec["supplier"],
            "status": "critical",
            "stockout_week": exc["stockout_week"],
            "qty": policy["quantity"],
            "moq": int(s.moq),
            "unit_cost": round(policy["spend"] / max(policy["quantity"], 1), 2),
            "value": policy["spend"],
            "lead_time_weeks": policy["arrival_week"],
            "within_budget": True,
            "route": "exception_resolution",
            "decision": "approved",
        }
        pos = pd.concat([pos, pd.DataFrame([row])], ignore_index=True)
    return pos


def workflow_agent(state: State) -> dict:
    skus, sales, inv = _data(state)
    fc, _ = _forecast(state, skus, sales)
    raw = state.get("pos")
    limit = AUTO_APPROVE_LIMIT[_domain(state)]
    pos = tools.route_approvals(pd.DataFrame(raw), limit) if raw else pd.DataFrame(columns=["decision"])
    excs = [dict(e) for e in state.get("exceptions") or []]
    audit = _log(
        "workflow_agent",
        "route_approvals",
        **{k: int(v) for k, v in pos.get("route", pd.Series(dtype=str)).value_counts().items()},
    )
    decisions = [
        _decision(r.po_id, "po", r.decision, "policy", r.value, r.route)
        for r in pos.itertuples()
        if r.decision != "pending"
    ]
    decisions += [
        _decision(e["exception_id"], "resolution", "approved", "policy", e["policy"]["cost"], "auto_approved")
        for e in excs
        if e["decision"] == "approved"
    ]

    pending = pos[pos.decision == "pending"] if len(pos) else pos
    pending_exc = [e for e in excs if e["decision"] == "pending"]
    allowed = set(pending.po_id) if len(pending) else set()
    allowed |= {e["exception_id"] for e in pending_exc}
    answers: dict[str, bool] = {}
    if allowed and state.get("interactive"):
        payload = {
            "pending": pending[["po_id", "sku", "status", "qty", "value", "route"]].to_dict("records")
            if len(pending)
            else [],
            "exceptions": [
                {
                    "exception_id": e["exception_id"],
                    "sku": e["sku"],
                    "action": e["recommendation"]["action"],
                    "supplier": e["recommendation"]["supplier"],
                    "quantity": e["policy"]["quantity"],
                    "spend": e["policy"]["spend"],
                    "defer_po_ids": e["recommendation"]["defer_po_ids"],
                    "units_protected": e["policy"]["units_protected"],
                    "rationale": e["recommendation"]["rationale"],
                }
                for e in pending_exc
            ],
        }
        # An invalid payload is never partly applied: the run stays paused, shows the errors and
        # waits for a valid one. Raising instead would leave a checkpoint that replays the bad
        # answers on every later resume.
        errors: list[str] = []
        while True:
            answers, errors = validate_decisions(interrupt({**payload, "errors": errors}), allowed)
            if not errors:
                break

        approved_value = float(pos[pos.decision == "approved"].value.sum()) if len(pos) else 0.0
        # With no cycle budget nothing may be approved that spends money.
        budget = float(state.get("budget") or 0.0)
        for po_id, ok in answers.items():
            if po_id not in set(pending.po_id):
                continue
            row = pos.loc[pos.po_id == po_id].iloc[0]
            if ok and approved_value + float(row.value) > budget:
                pos.loc[pos.po_id == po_id, "decision"] = "rejected"
                decisions.append(
                    _decision(po_id, "po", "rejected", "policy", row.value, row.route, "over budget")
                )
                continue
            pos.loc[pos.po_id == po_id, "decision"] = "approved" if ok else "rejected"
            approved_value += float(row.value) if ok else 0.0
            decisions.append(
                _decision(po_id, "po", "approved" if ok else "rejected", "planner", row.value, row.route)
            )
        for e in pending_exc:
            if e["exception_id"] not in answers:
                continue
            ok = answers[e["exception_id"]]
            targets = _deferral_targets(pos, e)
            # Only orders already counted as approved free budget; deferring a pending one frees nothing.
            freed = float(targets[targets.decision == "approved"].value.sum())
            extra = float(e["policy"]["spend"]) - freed
            if ok and approved_value + extra > budget:
                e["decision"] = "rejected"
                decisions.append(
                    _decision(
                        e["exception_id"],
                        "resolution",
                        "rejected",
                        "policy",
                        extra,
                        "needs_approval",
                        "over budget",
                    )
                )
                continue
            e["decision"] = "approved" if ok else "rejected"
            if ok:
                pos = _apply_resolution(pos, e, skus, targets.po_id)
                for po_id in targets.po_id:
                    row = pos.loc[pos.po_id == po_id].iloc[0]
                    decisions.append(
                        _decision(
                            po_id,
                            "po",
                            "deferred",
                            "planner",
                            row.value,
                            row.route,
                            f"funds {e['exception_id']}",
                        )
                    )
                approved_value = float(pos[pos.decision == "approved"].value.sum())
            decisions.append(
                _decision(
                    e["exception_id"],
                    "resolution",
                    e["decision"],
                    "planner",
                    e["policy"]["spend"],
                    "needs_approval",
                )
            )
        audit += _log(
            "human_planner",
            "decisions",
            approved=sum(answers.values()),
            rejected=len(answers) - sum(answers.values()),
            no_decision=len(allowed - set(answers)),
        )

    for item in sorted(allowed - set(answers)):
        value = (
            float(pos.loc[pos.po_id == item, "value"].iloc[0])
            if item in set(pos.get("po_id", []))
            else next(e["policy"]["spend"] for e in excs if e["exception_id"] == item)
        )
        decisions.append(
            _decision(item, "po" if item.startswith("PO-") else "resolution", "pending", "", value, "queue")
        )

    health = pd.DataFrame(state["health"])
    excess = health[health.status == "excess"]
    planned = pos[pos.route != "exception_resolution"] if len(pos) else pos
    crit = planned[planned.status == "critical"] if len(planned) else planned
    notes = []
    if len(crit):
        notes.append(
            f"Procurement: {len(crit)} critical SKUs will stock out before a normal order "
            f"lands; expedite requests raised."
        )
    if excs:
        by_action = pd.Series([e["recommendation"]["action"] for e in excs]).value_counts().to_dict()
        notes.append(
            f"Planner: {len(excs)} exceptions investigated ("
            + ", ".join(f"{k}: {v}" for k, v in by_action.items())
            + ")."
        )
    if (pos.decision == "pending").any():
        notes.append(f"Planner: {int((pos.decision == 'pending').sum())} POs await approval.")
    if len(pos) and (pos.route == "deferred_budget").any():
        notes.append(
            f"Finance: {int((pos.route == 'deferred_budget').sum())} POs deferred by the cycle budget."
        )
    reallocated = (
        int(((pos.decision == "deferred") & (pos.route != "deferred_budget")).sum()) if len(pos) else 0
    )
    if reallocated:
        notes.append(f"Finance: {reallocated} routine POs deferred to fund approved exception orders.")
    if len(excess):
        notes.append(
            f"Sales & ops: {len(excess)} SKUs hold more than the target cover; "
            f"consider redistribution or promotion to bring DIO down."
        )
    cycle_pos = pos[pos.route != "exception_resolution"] if len(pos) else pos
    kpis = tools.supply_chain_kpis(
        skus, inv, fc, health, cycle_pos if len(cycle_pos) else None, state.get("budget")
    )
    kpis |= _exception_kpis(excs)
    briefing, usage = _briefing(state, pos, kpis, notes)
    kpis["llm"] = summarise_usage(list(state.get("llm_usage") or []) + usage)
    return {
        "done": ["workflow"],
        "pos": pos.to_dict("records"),
        "exceptions": excs,
        "decisions": decisions,
        "kpis": kpis,
        "notifications": notes,
        "briefing": briefing,
        "llm_usage": usage,
        "audit": audit + _log("workflow_agent", "notify", messages=len(notes)),
    }


def _exception_kpis(excs: list[dict]) -> dict:
    if not excs:
        return {"exceptions_investigated": 0}
    return {
        "exceptions_investigated": len(excs),
        "exceptions_resolved_without_planner": sum(
            e["decision"] == "approved" for e in excs if e["policy"]["outcome"] == "auto_approved"
        ),
        "exceptions_escalated": sum(e["decision"] == "escalated" for e in excs),
        "exception_units_protected": round(
            sum(e["policy"]["units_protected"] for e in excs if e["decision"] in ("approved", "pending")), 1
        ),
        "exceptions_by_investigator": dict(Counter(e["investigator"] for e in excs)),
        "investigator_fallbacks": sum("fallback" in e for e in excs),
    }


_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUMBER.findall(text):
        try:
            out.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            continue
    return out


def ungrounded_numbers(text: str, facts: dict) -> set[float]:
    """Numbers in model text that do not appear in the facts, allowing values to be rounded,
    ratios to be quoted as percentages, and small counts (bullet numbers) to pass."""
    known: set[float] = set()
    for v in _numbers(json.dumps(facts, default=str)):
        known |= {round(v, 1), float(round(v)), round(v * 100, 1), float(round(v * 100))}
    return {round(n, 1) for n in _numbers(text) if round(n, 1) not in known and abs(n) > 10}


def _briefing(state, pos, kpis, notes) -> tuple[str, list[dict]]:
    facts = {
        "forecast": state.get("metrics"),
        "stock_status": pd.DataFrame(state["health"]).status.value_counts().to_dict(),
        "po_decisions": pos.decision.value_counts().to_dict() if len(pos) else {},
        "kpis": {k: v for k, v in kpis.items() if k != "llm"},
        "notifications": notes,
    }
    fallback = "\n".join(f"- {n}" for n in notes)
    llm = None if state.get("investigator") == "rules" else get_llm()
    if llm is None:
        return fallback, []
    try:
        started = time.perf_counter()
        msg = llm.invoke(
            "You are a supply-planning assistant. Write a 5-bullet briefing for the "
            "planning manager from these facts. Do not invent or change any number.\n"
            f"{json.dumps(facts, default=str)}"
        )
        usage = [usage_record("briefing", llm, msg, started)]
    except Exception as e:  # the workflow must never fail on the narrative
        return f"(LLM unavailable: {type(e).__name__})\n" + fallback, []
    text = str(msg.content)
    invented = ungrounded_numbers(text, facts)
    if invented:
        return (
            f"(Model briefing discarded: numbers not in the facts {sorted(invented)[:5]})\n" + fallback,
            usage,
        )
    return text, usage


def _plain(update: dict) -> dict:
    """Convert numpy/pandas scalars to plain Python so the checkpointer can store state."""
    return json.loads(json.dumps(update, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _node(name, fn):
    def run(state):
        started, wall = time.perf_counter(), _now()
        update = fn(state)
        span = {
            "run_id": state.get("run_id"),
            "node": name,
            "start": wall,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        return _plain({**update, "trace": [span]})

    return run


AGENTS = (
    ("demand_agent", demand_agent),
    ("inventory_agent", inventory_agent),
    ("po_agent", po_agent),
    ("investigation_agent", investigation_agent),
    ("workflow_agent", workflow_agent),
)


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("supervisor", _node("supervisor", supervisor))
    for name, fn in AGENTS:
        g.add_node(name, _node(name, fn))
        g.add_edge(name, "supervisor")
    g.set_entry_point("supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], [n for n, _ in AGENTS] + [END])
    return g.compile(checkpointer=checkpointer or MemorySaver())
