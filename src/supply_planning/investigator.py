"""Exception investigation: a tool-calling model loop, and a fixed rule-based playbook used
when no model is configured, the model call fails, or the run's model spend limit is reached.
Results record which investigator produced them (`llm` or `rules`).

In the model loop the model chooses which tools to call, in what order, and what to propose.
It cannot act. Before a proposal reaches `check_policy` it must be backed by the tool calls
that establish it and carry enough confidence; anything rejected is returned to the model
with the reasons so it can gather more evidence or revise. The exception is escalated to the
planner after MAX_POLICY_REJECTIONS rejections, MAX_INVESTIGATION_STEPS model turns, the
per-investigation token limit, or a confidence below MIN_CONFIDENCE."""

import json
import math
import time
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

from . import exceptions as ex
from .config import MAX_INVESTIGATION_STEPS, MAX_POLICY_REJECTIONS, MIN_CONFIDENCE
from .llm import SpendLimit, usage_record

SYSTEM_PROMPT = """You investigate one supply exception for a planning team and recommend what to do.

Exception kinds: late_supply (a critical SKU stocks out before its normal order can arrive),
inbound_late (an order in transit lands after the stock-out), unfunded (the SKU's order was
deferred because the cycle budget ran out), demand_spike (recent sales far above forecast),
excess (stock far above maximum cover).

Gather the evidence you need with the tools, compare the options, then call
submit_recommendation with one action:
- transfer: move stock from the second warehouse (quantity at most the projected lost sales)
- alternate_supplier: order from a faster alternative supplier (a multiple of its MOQ, within
  capacity, at most the projected lost sales rounded up to one MOQ); if the remaining budget
  does not cover it, list routine orders to defer in defer_po_ids from simulate_budget_reallocation
- hold: keep the current plan, when no procurement change is justified
- escalate: a planner must decide; say what they must decide

Prefer the option that protects the most margin for the least cost. A faster supplier only
helps if it arrives before the stock-out. Check demand signals when the forecast may be wrong.
Use only numbers that tools returned. List the facts you relied on in evidence, the options
you rejected and why in alternatives_considered, and your confidence from 0 to 1.

Your recommendation is checked against budget and purchasing policy. If it is rejected you
will see the reasons and may revise it. Call request_human_approval when no option is
acceptable or the evidence is inconclusive."""

# The tool calls that must precede each action, so a proposal is grounded in data.
EVIDENCE = {
    "transfer": ("check_transfer_availability",),
    "alternate_supplier": ("get_supplier_options",),
    "hold": ("get_demand_signals",),
}


class _SkuArgs(BaseModel):
    sku: str


class _ImpactArgs(BaseModel):
    sku: str
    quantity: float = Field(0, description="units of additional supply")
    arrival_week: int | None = Field(None, description="week the supply arrives, 1 = next week")


class _ReallocationArgs(BaseModel):
    amount: float = Field(description="spend that must be funded this cycle")


class _SubmitArgs(BaseModel):
    action: ex.Action
    quantity: int = 0
    supplier: str | None = None
    defer_po_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    evidence: list[str] = Field(default_factory=list)
    alternatives_considered: list[ex.Alternative] = Field(default_factory=list)
    confidence: float = Field(description="0 to 1")


class _EscalateArgs(BaseModel):
    reason: str


def _tools(ctx: ex.ExceptionContext, exc: dict) -> dict[str, Callable[..., Any]]:
    return {
        "get_inventory_position": lambda sku: ex.get_inventory_position(ctx, sku),
        "get_open_purchase_orders": lambda sku: ex.get_open_purchase_orders(ctx, sku),
        "get_demand_signals": lambda sku: ex.get_demand_signals(ctx, sku),
        "get_supplier_options": lambda sku: ex.get_supplier_options(ctx, sku),
        "check_transfer_availability": lambda sku: ex.check_transfer_availability(ctx, sku),
        "simulate_stockout_impact": lambda sku, quantity=0, arrival_week=None: ex.simulate_stockout_impact(
            ctx, sku, quantity, arrival_week
        ),
        "simulate_budget_reallocation": lambda amount: ex.simulate_budget_reallocation(
            ctx, amount, exclude_sku=exc["sku"]
        ),
    }


_SCHEMAS: dict[str, tuple[type[BaseModel], str]] = {
    "get_inventory_position": (
        _SkuArgs,
        "Stock on hand, demand, cover, stock-out week and order-up-to level.",
    ),
    "get_open_purchase_orders": (_SkuArgs, "Orders already in transit and this cycle's proposed order."),
    "get_demand_signals": (
        _SkuArgs,
        "Recent actual sales against the forecast: spikes and overstated forecasts.",
    ),
    "get_supplier_options": (
        _SkuArgs,
        "Primary and alternative suppliers: lead time, unit cost, MOQ, capacity.",
    ),
    "check_transfer_availability": (
        _SkuArgs,
        "Free stock at the second warehouse and the cost to transfer it.",
    ),
    "simulate_stockout_impact": (_ImpactArgs, "Projected lost units and margin, with optional extra supply."),
    "simulate_budget_reallocation": (
        _ReallocationArgs,
        "Remaining budget, and routine orders that could be deferred to fund a spend.",
    ),
    "submit_recommendation": (_SubmitArgs, "Submit the recommendation for the policy check."),
    "request_human_approval": (_EscalateArgs, "Escalate to the planner."),
}


def _tool_specs() -> list[StructuredTool]:
    def unused(**_):
        raise RuntimeError("tools are executed by the investigation loop")

    return [
        StructuredTool.from_function(func=unused, name=name, description=desc, args_schema=schema)
        for name, (schema, desc) in _SCHEMAS.items()
    ]


def _finish(exc, investigator, calls, rec, result, usage, rejections, note=None) -> dict:
    decision = {
        "auto_approved": "approved",
        "needs_approval": "pending",
        "escalated": "escalated",
        "rejected": "escalated",
    }[result.outcome]
    return {
        **exc,
        "investigator": investigator,
        "tool_calls": calls,
        "policy_rejections": rejections,
        "recommendation": rec.model_dump(),
        "policy": {
            "outcome": result.outcome,
            "reasons": result.reasons,
            "quantity": result.quantity,
            "spend": result.spend,
            "freed": result.freed,
            "cost": result.cost,
            "units_protected": result.units_protected,
            "arrival_week": result.arrival_week,
        },
        "decision": decision,
        "llm_usage": usage,
        **({"note": note} if note else {}),
    }


def _decide(ctx, exc, rec: ex.Recommendation) -> ex.PolicyResult:
    result = ex.check_policy(rec, exc, ctx)
    ex.reserve(ctx, rec, result, exc["sku"])
    return result


def _escalate(exc, reason: str, **extra) -> ex.Recommendation:
    return ex.Recommendation(
        exception_id=exc["exception_id"], action="escalate", rationale=reason[:1000], **extra
    )


def _missing_evidence(rec: ex.Recommendation, called: set[str]) -> list[str]:
    needed = list(EVIDENCE.get(rec.action, ()))
    if rec.defer_po_ids:
        needed.append("simulate_budget_reallocation")
    return [f"call {t} before proposing {rec.action}" for t in needed if t not in called]


def investigate_with_llm(
    llm,
    exc: dict,
    ctx: ex.ExceptionContext,
    limit: SpendLimit | None = None,
    max_steps=MAX_INVESTIGATION_STEPS,
) -> dict:
    limit = limit or SpendLimit()
    tools = _tools(ctx, exc)
    bound = llm.bind_tools(_tool_specs())
    brief = {
        k: exc[k]
        for k in ("exception_id", "sku", "kind", "status", "stockout_week", "lead_time_weeks", "po_id")
        if k in exc
    }
    messages: list[BaseMessage] = [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(f"Exception: {json.dumps(brief)}"),
    ]
    calls: list[dict] = []
    usage: list[dict] = []
    rejections = 0

    def done(rec, note=None):
        return _finish(exc, "llm", calls, rec, _decide(ctx, exc, rec), usage, rejections, note)

    for _ in range(max_steps):
        started = time.perf_counter()
        ai = bound.invoke(messages)
        record = usage_record("investigator", llm, ai, started)
        usage.append(record)
        limit.record(record)
        messages.append(ai)
        tokens = sum(u["input_tokens"] + u["output_tokens"] for u in usage)
        if tokens > limit.max_tokens_per_investigation:
            return done(_escalate(exc, f"token limit {limit.max_tokens_per_investigation:,} reached"))
        if not isinstance(ai, AIMessage) or not ai.tool_calls:
            messages.append(HumanMessage("Call a tool, or finish with submit_recommendation."))
            continue
        for call in ai.tool_calls:
            name, args = call["name"], call.get("args") or {}
            calls.append({"tool": name, "args": args})
            # Evidence counts only when gathered for this exception's SKU.
            called = {c["tool"] for c in calls if c["args"].get("sku", exc["sku"]) == exc["sku"]}
            if name == "request_human_approval":
                return done(_escalate(exc, str(args.get("reason", ""))))
            if name == "submit_recommendation":
                try:
                    rec = ex.Recommendation.model_validate({**args, "exception_id": exc["exception_id"]})
                except ValidationError as e:
                    reply: Any = {"accepted": False, "reasons": [err["msg"] for err in e.errors()]}
                else:
                    if rec.action != "escalate" and (rec.confidence or 0.0) < MIN_CONFIDENCE:
                        stated = "not stated" if rec.confidence is None else f"{rec.confidence:.2f}"
                        return done(
                            _escalate(
                                exc,
                                f"confidence {stated}, below {MIN_CONFIDENCE}: {rec.rationale}",
                                evidence=rec.evidence,
                                alternatives_considered=[
                                    ex.Alternative(action=rec.action, supplier=rec.supplier)
                                ],
                                confidence=rec.confidence,
                            )
                        )
                    missing = _missing_evidence(rec, called)
                    result = None if missing else _decide(ctx, exc, rec)
                    if result is not None and result.outcome != "rejected":
                        return _finish(exc, "llm", calls, rec, result, usage, rejections)
                    reasons = missing or (result.reasons if result else [])
                    rejections += 1
                    if rejections >= MAX_POLICY_REJECTIONS:
                        return done(_escalate(exc, "not accepted: " + "; ".join(reasons)))
                    reply = {"accepted": False, "reasons": reasons}
            elif name in tools:
                try:
                    reply = tools[name](**args)
                except Exception as e:
                    reply = {"error": f"{type(e).__name__}: {e}"}
            else:
                reply = {"error": f"unknown tool {name}"}
            messages.append(ToolMessage(json.dumps(reply, default=str), tool_call_id=call["id"]))
    return done(_escalate(exc, f"no accepted recommendation within {max_steps} model turns"))


def investigate_with_rules(exc: dict, ctx: ex.ExceptionContext) -> dict:
    """Fixed playbook. Excess and overstated forecasts: hold. Demand spikes: escalate. Critical
    SKUs: a warehouse transfer first (cheapest), then the cheapest faster supplier, funded by
    deferring routine orders if the budget is spent, otherwise escalate."""
    sku = exc["sku"]
    calls: list[dict] = []
    tools = _tools(ctx, exc)

    def call(name, **args):
        calls.append({"tool": name, "args": args})
        return tools[name](**args)

    def finish(rec, result):
        return _finish(exc, "rules", calls, rec, result, [], 0)

    pos = call("get_inventory_position", sku=sku)
    signals = call("get_demand_signals", sku=sku)
    if exc["kind"] == "excess" or (exc["kind"] != "demand_spike" and signals["forecast_overstated"]):
        rec = ex.Recommendation(
            exception_id=exc["exception_id"],
            action="hold",
            rationale="no procurement change: stock exceeds cover or recent sales are well below forecast",
            evidence=[
                f"weeks of cover {pos['weeks_of_cover']}",
                f"recent/forecast {signals['recent_vs_forecast']}",
            ],
        )
        result = _decide(ctx, exc, rec)
        if result.outcome != "rejected":
            return finish(rec, result)
    if exc["kind"] == "demand_spike":
        calls.append({"tool": "request_human_approval", "args": {}})
        rec = _escalate(
            exc, f"sales running {signals['spike_vs_forecast']}x forecast; confirm before reordering"
        )
        return finish(rec, _decide(ctx, exc, rec))

    call("get_open_purchase_orders", sku=sku)
    lost = float(call("simulate_stockout_impact", sku=sku)["lost_units_current_plan"])
    candidates: list[ex.Recommendation] = []

    transfer = call("check_transfer_availability", sku=sku)
    qty = int(min(transfer["available_units"], math.ceil(lost)))
    if qty > 0:
        candidates.append(
            ex.Recommendation(
                exception_id=exc["exception_id"],
                action="transfer",
                quantity=qty,
                rationale=f"{qty} units free at {transfer['warehouse']}",
            )
        )

    options = call("get_supplier_options", sku=sku)["options"]
    faster = [o for o in options if o["supplier"] != "primary" and o["arrives_before_stockout"]]
    for o in sorted(faster, key=lambda o: o["unit_cost"]):
        qty = ex.smallest_order(lost, o["moq"], o["capacity_units"])
        if qty <= 0:
            continue
        spend = qty * o["unit_cost"]
        defer: list[str] = []
        if spend > ctx.remaining_budget():
            plan = call("simulate_budget_reallocation", amount=spend)
            if not plan["feasible"]:
                continue
            defer = plan["defer_po_ids"]
        candidates.append(
            ex.Recommendation(
                exception_id=exc["exception_id"],
                action="alternate_supplier",
                quantity=qty,
                supplier=o["supplier"],
                defer_po_ids=defer,
                rationale=f"{o['supplier']} delivers in {o['lead_time_weeks']} weeks",
            )
        )

    rejected: list[ex.Alternative] = []
    for rec in candidates:
        result = _decide(ctx, exc, rec)
        if result.outcome != "rejected":
            rec.alternatives_considered = rejected
            return finish(rec, result)
        rejected.append(
            ex.Alternative(action=rec.action, supplier=rec.supplier, reason="; ".join(result.reasons)[:300])
        )
    calls.append({"tool": "request_human_approval", "args": {}})
    rec = _escalate(exc, "no transfer or faster supplier passes policy", alternatives_considered=rejected)
    return finish(rec, _decide(ctx, exc, rec))


def investigate(exc: dict, ctx: ex.ExceptionContext, llm=None, limit: SpendLimit | None = None) -> dict:
    if llm is None:
        return investigate_with_rules(exc, ctx)
    if limit is not None and limit.run_exhausted():
        result = investigate_with_rules(exc, ctx)
        result["note"] = f"rules used: run model spend limit ${limit.max_cost_per_run_usd:.2f} reached"
        result["fallback"] = "spend_limit"
        return result
    try:
        return investigate_with_llm(llm, exc, ctx, limit)
    except (AttributeError, KeyError, NameError, TypeError, ZeroDivisionError):
        raise  # defects in this code, not provider failures; falling back would hide them
    except Exception as e:
        # A provider outage must not stop the cycle; the playbook gives a policy-checked answer.
        result = investigate_with_rules(exc, ctx)
        result["note"] = f"rules used: model call failed ({type(e).__name__})"
        result["fallback"] = "model_error"
        return result
