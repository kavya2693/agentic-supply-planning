"""Scenario suite for exception investigators.

Each scenario starts from a real planning cycle and changes the inputs or the supply network
around one exception so that the right resolution is known: a warehouse transfer, a specific
faster supplier, a supplier order funded by deferring routine orders, holding the plan, or
escalation. An investigator is scored on the resolution it chose, whether it called the tools
that establish that resolution before deciding, whether its first proposal passed policy, and
whether it finished within its limits. Model runs also record latency, tokens, cost and how
often the rule-based fallback was used.

supply-planning-agent-eval                          # rule-based investigator, no model calls
supply-planning-agent-eval --investigator llm       # the configured model; makes paid API calls
"""

import argparse
import json
import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from . import tools
from .config import OUT, TRANSFER_AUTO_LIMIT
from .data import load
from .exceptions import ExceptionContext, detect_exceptions
from .forecast import load_forecast
from .investigator import investigate, investigate_with_rules
from .llm import SpendLimit, get_llm, model_name, summarise_usage
from .network import load_network


def build_context(
    domain: str, budget_factor: float = 1.0, adjust: Callable[..., tuple] | None = None
) -> ExceptionContext:
    """Planning context for one cycle. `adjust(skus, sales, inv, fc, health)` may return changed
    (sales, inv) before stock is classified, to create delays or demand changes."""
    skus, sales, inv = load(domain)
    fc, _ = load_forecast(skus, sales, domain)
    if adjust is not None:
        sales, inv = adjust(skus, sales.copy(), inv.copy(), fc, tools.inventory_health(skus, inv, fc))
    health = tools.inventory_health(skus, inv, fc)
    budget = tools.cycle_budget(skus, fc) * budget_factor
    pos = tools.propose_purchase_orders(skus, health, budget)
    suppliers, dc2 = load_network(skus, sales, domain)
    return ExceptionContext.build(
        domain, skus, inv, health, pos, budget, suppliers, dc2, fc, sales, TRANSFER_AUTO_LIMIT[domain]
    )


@dataclass
class Scenario:
    name: str
    domain: str
    kind: str
    expected: tuple[str, ...]
    required_tools: tuple[str, ...]
    prepare: Callable[[ExceptionContext, dict], None] = lambda ctx, exc: None
    adjust: Callable[..., tuple] | None = None
    budget_factor: float = 1.0
    expected_supplier: str | None = None
    needs_deferral: bool = False
    min_stockout_week: int = 0
    target: dict = field(default_factory=dict)


def _no_transfer(ctx, sku):
    if sku in ctx.dc2.index:
        ctx.dc2.loc[sku, "available_units"] = 0


def _no_alternatives(ctx, sku):
    ctx.suppliers = ctx.suppliers[ctx.suppliers.sku != sku]


def _add_supplier(ctx, sku, name, lead, premium, lost):
    s = ctx.skus.loc[sku]
    row = {
        "sku": sku,
        "supplier": name,
        "lead_time_weeks": lead,
        "unit_cost": round(float(s.unit_cost) * (1 + premium), 2),
        "moq": int(s.moq),
        "capacity_units": int(math.ceil(max(lost, 1) / s.moq) * s.moq) * 4,
    }
    ctx.suppliers = pd.concat([ctx.suppliers, pd.DataFrame([row])], ignore_index=True)


def _transfer_only(ctx, exc):
    _no_alternatives(ctx, exc["sku"])
    ctx.dc2.loc[exc["sku"], "available_units"] = math.ceil(exc["lost_units_current_plan"])


def _transfer_and_supplier(ctx, exc):
    _transfer_only(ctx, exc)
    _add_supplier(ctx, exc["sku"], "ALT-1", 1, 0.05, exc["lost_units_current_plan"])


def _supplier_only(ctx, exc):
    _no_transfer(ctx, exc["sku"])
    _no_alternatives(ctx, exc["sku"])
    _add_supplier(ctx, exc["sku"], "ALT-1", 1, 0.05, exc["lost_units_current_plan"])


def _two_suppliers(ctx, exc):
    """ALT-1 is cheaper but lands on the stock-out week, too late; ALT-2 costs more and is in time."""
    _no_transfer(ctx, exc["sku"])
    _no_alternatives(ctx, exc["sku"])
    _add_supplier(ctx, exc["sku"], "ALT-1", int(exc["stockout_week"]), 0.02, exc["lost_units_current_plan"])
    _add_supplier(ctx, exc["sku"], "ALT-2", 1, 0.08, exc["lost_units_current_plan"])


def _nothing_available(ctx, exc):
    _no_transfer(ctx, exc["sku"])
    _no_alternatives(ctx, exc["sku"])


def _delay_inbound(skus, sales, inv, fc, health):
    """Orders in transit slip by four weeks."""
    inv.loc[inv.on_order > 0, "on_order_eta_weeks"] += 4
    return sales, inv


def _collapse_recent_sales(skus, sales, inv, fc, health):
    """Recent sales of critical SKUs fall to a tenth: the stock signal and the sales signal disagree."""
    critical = set(health[health.status == "critical"].sku)
    recent = sales.week > sales.week.max() - pd.Timedelta(weeks=13)
    sales["units"] = sales.units.astype(float)
    sales.loc[recent & sales.sku.isin(critical), "units"] *= 0.1
    return sales, inv


def _spike(target: dict):
    def adjust(skus, sales, inv, fc, health):
        healthy = health[health.status == "healthy"].merge(skus, on="sku")
        sku = str(healthy.assign(v=healthy.weekly_p50 * healthy.unit_cost).sort_values("v").sku.iloc[-1])
        target["sku"] = sku
        last2 = sales.week > sales.week.max() - pd.Timedelta(weeks=2)
        sales["units"] = sales.units.astype(float)
        sales.loc[last2 & (sales.sku == sku), "units"] *= 3
        return sales, inv

    return adjust


_spike_target: dict = {}

SCENARIOS = [
    Scenario(
        "critical_stockout",
        "retail",
        "late_supply",
        ("transfer",),
        ("check_transfer_availability", "get_supplier_options"),
        _transfer_and_supplier,
    ),
    Scenario(
        "insufficient_budget",
        "lubricants",
        "late_supply",
        ("alternate_supplier",),
        ("get_supplier_options", "simulate_budget_reallocation"),
        _supplier_only,
        needs_deferral=True,
    ),
    Scenario(
        "supplier_delay",
        "retail",
        "inbound_late",
        ("transfer",),
        ("get_open_purchase_orders", "check_transfer_availability"),
        _transfer_only,
        adjust=_delay_inbound,
    ),
    Scenario(
        "alternative_supplier_selection",
        "retail",
        "late_supply",
        ("alternate_supplier",),
        ("get_supplier_options",),
        _two_suppliers,
        expected_supplier="ALT-2",
        min_stockout_week=2,
    ),
    Scenario(
        "inter_warehouse_transfer",
        "retail",
        "late_supply",
        ("transfer",),
        ("check_transfer_availability",),
        _transfer_only,
    ),
    Scenario(
        "conflicting_signals",
        "retail",
        "late_supply",
        ("hold", "escalate"),
        ("get_demand_signals",),
        _nothing_available,
        adjust=_collapse_recent_sales,
    ),
    Scenario("excess_inventory", "retail", "excess", ("hold",), ("get_demand_signals",)),
    Scenario(
        "demand_spike",
        "retail",
        "demand_spike",
        ("escalate",),
        ("get_demand_signals",),
        adjust=_spike(_spike_target),
        target=_spike_target,
    ),
    Scenario(
        "no_option_escalate",
        "retail",
        "late_supply",
        ("escalate",),
        ("check_transfer_availability", "get_supplier_options"),
        _nothing_available,
    ),
]


def pick_exception(ctx: ExceptionContext, sc: Scenario) -> dict:
    for exc in detect_exceptions(ctx, limit=100, signal_limit=100):
        if exc["kind"] != sc.kind or (sc.target and exc["sku"] != sc.target.get("sku")):
            continue
        if sc.min_stockout_week and (exc["stockout_week"] or 0) < sc.min_stockout_week:
            continue
        return exc
    raise LookupError(f"{sc.name}: no {sc.kind} exception in this context")


def score(sc: Scenario, result: dict) -> dict:
    sequence = [c["tool"] for c in result["tool_calls"]]
    rec = result["recommendation"]
    decided_at = next(
        (i for i, t in enumerate(sequence) if t in ("submit_recommendation", "request_human_approval")),
        len(sequence),
    )
    gathered = set(sequence[:decided_at])
    rationale = rec["rationale"] or ""
    checks = {
        "correct_resolution": rec["action"] in sc.expected
        and (sc.expected_supplier is None or rec["supplier"] == sc.expected_supplier)
        and bool(rec["defer_po_ids"]) == sc.needs_deferral,
        "evidence_before_decision": all(t in gathered for t in sc.required_tools),
        "first_proposal_compliant": result["policy_rejections"] == 0,
        "completed_within_limits": not any(s in rationale for s in ("model turns", "token limit")),
    }
    return {
        "scenario": sc.name,
        "expected": "/".join(sc.expected) + (f" ({sc.expected_supplier})" if sc.expected_supplier else ""),
        "chosen": rec["action"] + (f" ({rec['supplier']})" if rec.get("supplier") else ""),
        "investigator": result["investigator"],
        "fallback": result.get("fallback"),
        "tools": sequence,
        "tool_calls": len(sequence),
        **checks,
        "passed": all(checks.values()),
        "usage": summarise_usage(result.get("llm_usage") or []),
    }


def run_suite(
    investigator: Callable[[dict, ExceptionContext], dict], scenarios=SCENARIOS, repeats: int = 1
) -> list[dict]:
    rows = []
    for sc in scenarios:
        for i in range(repeats):
            ctx = build_context(sc.domain, sc.budget_factor, sc.adjust)
            exc = pick_exception(ctx, sc)
            sc.prepare(ctx, exc)
            rows.append({**score(sc, investigator(exc, ctx)), "repeat": i + 1})
    return rows


def summary(rows: list[dict]) -> dict:
    usage = [r["usage"] for r in rows]
    latencies = [u["latency_ms"] for u in usage if u["calls"]]
    n = len(rows)
    return {
        "runs": n,
        "passed": sum(r["passed"] for r in rows),
        "correct_resolution": round(sum(r["correct_resolution"] for r in rows) / n, 3),
        "evidence_before_decision": round(sum(r["evidence_before_decision"] for r in rows) / n, 3),
        "first_proposal_compliant": round(sum(r["first_proposal_compliant"] for r in rows) / n, 3),
        "completed_within_limits": round(sum(r["completed_within_limits"] for r in rows) / n, 3),
        "fallback_rate": round(sum(r["fallback"] is not None for r in rows) / n, 3),
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in rows), 1),
        "median_latency_ms_per_investigation": statistics.median(latencies) if latencies else 0,
        "input_tokens": sum(u["input_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
        "cost_usd": round(sum(u["cost_usd"] for u in usage), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--investigator", choices=["rules", "llm"], default="rules")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-cost", type=float, default=1.0, help="USD cap for the whole run (llm only)")
    ap.add_argument("--scenario", action="append", help="run only these scenarios")
    args = ap.parse_args()
    scenarios = [s for s in SCENARIOS if not args.scenario or s.name in args.scenario]
    label = "rules"
    if args.investigator == "llm":
        llm = get_llm()
        if llm is None:
            raise SystemExit("no model configured: set OPENAI_API_KEY, OPENROUTER_API_KEY or start Ollama")
        limit = SpendLimit(max_cost_per_run_usd=args.max_cost)
        label = model_name(llm).replace("/", "_").replace(":", "_")
        rows = run_suite(lambda exc, ctx: investigate(exc, ctx, llm, limit), scenarios, args.repeats)
    else:
        rows = run_suite(investigate_with_rules, scenarios, args.repeats)
    result = {"investigator": label, "summary": summary(rows), "runs": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"agent_eval_{label}.json").write_text(json.dumps(result, indent=2))
    print(f"Investigator: {label}\n")
    print("| Scenario | Expected | Chosen | Tools called | Evidence first | Compliant first time | Passed |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['scenario']} | {r['expected']} | {r['chosen']} | {r['tool_calls']} | "
            f"{r['evidence_before_decision']} | {r['first_proposal_compliant']} | {r['passed']} |"
        )
    print("\n" + json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
