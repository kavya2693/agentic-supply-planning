"""Supply exceptions, the tools an investigator uses on them, and the policy that decides
whether a proposed resolution may proceed.

Exception kinds:
- late_supply: a critical SKU stocks out before an order from its normal supplier can arrive
- inbound_late: as late_supply, and an order already in transit lands after the stock-out
- unfunded: a critical SKU whose order was deferred because the cycle budget ran out
- demand_spike: recent sales run well above the forecast the plan is based on
- excess: stock far above the SKU's maximum cover

Investigators (model or rules) propose a resolution; `check_policy` recomputes every
quantity and value from the data and has the final say. A model's numbers are never used
as given."""

import math
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from .config import GROSS_MARGIN, MAX_EXCEPTIONS, MAX_SIGNAL_EXCEPTIONS
from .tools import project_stock

Action = Literal["transfer", "alternate_supplier", "hold", "escalate"]

# A spike must stand out against both the forecast and the SKU's own 13-week history, so one
# lumpy B2B order does not count. An overstated forecast must show recent sales below both the
# forecast and the same weeks last year, so an approaching seasonal peak does not count.
SPIKE_RATIO = 1.6
OVERSTATED_RATIO = 0.5


class Alternative(BaseModel):
    action: Action
    supplier: str | None = None
    reason: str = Field(default="", max_length=300)


class Recommendation(BaseModel):
    exception_id: str
    action: Action
    quantity: int = Field(default=0, ge=0)
    supplier: str | None = None
    defer_po_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=1000)
    evidence: list[str] = Field(
        default_factory=list, description="facts from tool results behind the decision"
    )
    alternatives_considered: list[Alternative] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)


@dataclass
class PolicyResult:
    outcome: Literal["auto_approved", "needs_approval", "escalated", "rejected"]
    reasons: list[str] = field(default_factory=list)
    quantity: int = 0
    spend: float = 0.0
    freed: float = 0.0
    cost: float = 0.0
    units_protected: float = 0.0
    arrival_week: int | None = None


def sales_signals(sales: pd.DataFrame) -> pd.DataFrame:
    weekly = sales.pivot(index="sku", columns="week", values="units").sort_index(axis=1)
    values = weekly.to_numpy(float)
    return pd.DataFrame(
        {
            "last_2wk": values[:, -2:].mean(1),
            "last_4wk": values[:, -4:].mean(1),
            "last_13wk": values[:, -13:].mean(1),
            "same_13wk_last_year": values[:, -65:-52].mean(1),
        },
        index=weekly.index,
    )


@dataclass
class ExceptionContext:
    domain: str
    skus: pd.DataFrame
    inv: pd.DataFrame
    health: pd.DataFrame
    pos: pd.DataFrame
    budget: float
    suppliers: pd.DataFrame
    dc2: pd.DataFrame
    p50: pd.DataFrame
    signals: pd.DataFrame
    transfer_auto_limit: float
    committed: float = 0.0
    reserved_pos: set[str] = field(default_factory=set)
    reserved_transfer: dict[str, float] = field(default_factory=dict)

    @classmethod
    def build(cls, domain, skus, inv, health, pos, budget, suppliers, dc2, fc, sales, transfer_auto_limit):
        return cls(
            domain=domain,
            skus=skus.set_index("sku"),
            inv=inv.set_index("sku"),
            health=health.set_index("sku"),
            pos=pos.reset_index(drop=True),
            budget=float(budget or 0.0),
            suppliers=suppliers,
            dc2=dc2.set_index("sku"),
            p50=fc.pivot(index="sku", columns="week_ahead", values="p50"),
            signals=sales_signals(sales),
            transfer_auto_limit=transfer_auto_limit,
        )

    def po_for(self, sku: str) -> dict | None:
        rows = self.pos[self.pos.sku == sku]
        return None if rows.empty else rows.iloc[0].to_dict()

    def remaining_budget(self) -> float:
        funded = float(self.pos[self.pos.within_budget].value.sum()) if len(self.pos) else 0.0
        return round(self.budget - funded - self.committed, 2)

    def lost_units(self, sku: str, extra: dict[int, float] | None = None, include_po: bool = True) -> float:
        """Projected lost sales over the protection window under the current plan plus `extra` arrivals."""
        h, i = self.health.loc[sku], self.inv.loc[sku]
        arrivals: dict[int, float] = {}
        po = self.po_for(sku)
        if include_po and po is not None and po["within_budget"] and po["sku"] not in self._deferred_skus():
            arrivals[int(po["lead_time_weeks"])] = float(po["qty"])
        for week, units in (extra or {}).items():
            arrivals[week] = arrivals.get(week, 0.0) + units
        d50 = self.p50.loc[sku].to_numpy()[: int(h.protection_weeks)]
        return float(project_stock(i.on_hand, i.on_order, i.on_order_eta_weeks, d50, arrivals)[1])

    def _deferred_skus(self) -> set[str]:
        return set(self.pos[self.pos.po_id.isin(self.reserved_pos)].sku)

    def margin(self, sku: str, units: float) -> float:
        return round(units * float(self.skus.loc[sku, "unit_cost"]) * GROSS_MARGIN, 2)

    def is_spike(self, sku: str) -> bool:
        s = self.signals.loc[sku]
        return self.forecast_ratio(sku, "last_2wk") >= SPIKE_RATIO and s.last_2wk >= SPIKE_RATIO * max(
            float(s.last_13wk), 1e-6
        )

    def is_overstated(self, sku: str) -> bool:
        s = self.signals.loc[sku]
        return self.forecast_ratio(
            sku, "last_13wk"
        ) < OVERSTATED_RATIO and s.last_13wk < OVERSTATED_RATIO * float(s.same_13wk_last_year)

    def forecast_ratio(self, sku: str, window: str) -> float:
        p50 = float(self.p50.loc[sku].to_numpy()[:4].mean())
        return float(self.signals.loc[sku, window]) / max(p50, 1e-6)


def _base(ctx: ExceptionContext, sku: str, kind: str) -> dict:
    h = ctx.health.loc[sku]
    po = ctx.po_for(sku)
    lost = ctx.lost_units(sku)
    return {
        "sku": sku,
        "kind": kind,
        "status": h.status,
        "stockout_week": None if pd.isna(h.stockout_week) else int(h.stockout_week),
        "lead_time_weeks": int(ctx.skus.loc[sku, "lead_time_weeks"]),
        "po_id": None if po is None else po["po_id"],
        "lost_units_current_plan": round(lost, 1),
        "lost_margin_current_plan": ctx.margin(sku, lost),
    }


def detect_exceptions(
    ctx: ExceptionContext, limit: int = MAX_EXCEPTIONS, signal_limit: int = MAX_SIGNAL_EXCEPTIONS
) -> list[dict]:
    """Critical SKUs ranked by margin lost under the current plan (top `limit`), then the
    largest demand spikes and excess positions (top `signal_limit` of each)."""
    critical = []
    for sku, h in ctx.health[ctx.health.status == "critical"].iterrows():
        sku = str(sku)
        if ctx.lost_units(sku) <= 0:
            continue
        po, i = ctx.po_for(sku), ctx.inv.loc[sku]
        if po is not None and not po["within_budget"]:
            kind = "unfunded"
        elif i.on_order > 0 and not pd.isna(h.stockout_week) and i.on_order_eta_weeks >= h.stockout_week:
            kind = "inbound_late"
        else:
            kind = "late_supply"
        critical.append(_base(ctx, sku, kind))
    critical.sort(key=lambda r: -r["lost_margin_current_plan"])

    others = ctx.health[ctx.health.status != "critical"]
    spikes = sorted(
        (s for s in map(str, others.index) if ctx.is_spike(s)),
        key=lambda s: -ctx.forecast_ratio(s, "last_2wk") * float(ctx.skus.loc[s, "unit_cost"]),
    )
    excess = others[others.status == "excess"]
    excess_value = (excess.weeks_of_cover - ctx.skus.loc[excess.index, "max_cover_weeks"]) * excess.weekly_p50
    excess_value *= ctx.skus.loc[excess.index, "unit_cost"]
    rows = critical[:limit]
    rows += [_base(ctx, s, "demand_spike") for s in spikes[:signal_limit]]
    rows += [
        _base(ctx, str(s), "excess") for s in excess_value.sort_values(ascending=False).index[:signal_limit]
    ]
    return [{"exception_id": f"EXC-{i + 1:03d}", **r} for i, r in enumerate(rows)]


def get_demand_signals(ctx: ExceptionContext, sku: str) -> dict:
    p50 = float(ctx.p50.loc[sku].to_numpy()[:4].mean())
    s = ctx.signals.loc[sku]
    return {
        "sku": sku,
        "forecast_p50_next_4wk": round(p50, 1),
        "actual_last_2wk": round(float(s.last_2wk), 1),
        "actual_last_4wk": round(float(s.last_4wk), 1),
        "actual_last_13wk": round(float(s.last_13wk), 1),
        "actual_same_13wk_last_year": round(float(s.same_13wk_last_year), 1),
        "recent_vs_forecast": round(ctx.forecast_ratio(sku, "last_4wk"), 2),
        "spike_vs_forecast": round(ctx.forecast_ratio(sku, "last_2wk"), 2),
        "forecast_overstated": bool(ctx.is_overstated(sku)),
        "demand_spike": bool(ctx.is_spike(sku)),
    }


def get_inventory_position(ctx: ExceptionContext, sku: str) -> dict:
    h, i = ctx.health.loc[sku], ctx.inv.loc[sku]
    return {
        "sku": sku,
        "status": h.status,
        "on_hand": float(i.on_hand),
        "weekly_demand_p50": float(h.weekly_p50),
        "weeks_of_cover": float(h.weeks_of_cover),
        "stockout_week": None if pd.isna(h.stockout_week) else int(h.stockout_week),
        "primary_lead_time_weeks": int(ctx.skus.loc[sku, "lead_time_weeks"]),
        "order_up_to": float(h.order_up_to),
        "position": float(h.position),
        "protection_weeks": int(h.protection_weeks),
    }


def get_open_purchase_orders(ctx: ExceptionContext, sku: str) -> dict:
    i = ctx.inv.loc[sku]
    po = ctx.po_for(sku)
    return {
        "sku": sku,
        "incoming": {"units": float(i.on_order), "eta_week": int(i.on_order_eta_weeks)}
        if i.on_order > 0
        else None,
        "this_cycle": None
        if po is None
        else {
            "po_id": po["po_id"],
            "qty": int(po["qty"]),
            "value": float(po["value"]),
            "funded": bool(po["within_budget"]),
            "arrival_week": int(po["lead_time_weeks"]),
        },
    }


def get_supplier_options(ctx: ExceptionContext, sku: str) -> dict:
    s = ctx.skus.loc[sku]
    stockout = ctx.health.loc[sku, "stockout_week"]
    options = [
        {
            "supplier": "primary",
            "source": s.source,
            "lead_time_weeks": int(s.lead_time_weeks),
            "unit_cost": float(s.unit_cost),
            "moq": int(s.moq),
            "capacity_units": None,
        }
    ]
    for r in ctx.suppliers[ctx.suppliers.sku == sku].itertuples():
        options.append(
            {
                "supplier": r.supplier,
                "source": "alternative",
                "lead_time_weeks": int(r.lead_time_weeks),
                "unit_cost": float(r.unit_cost),
                "moq": int(r.moq),
                "capacity_units": int(r.capacity_units),
            }
        )
    for o in options:
        o["arrives_before_stockout"] = bool(pd.isna(stockout) or o["lead_time_weeks"] < stockout)
    return {"sku": sku, "options": options}


def check_transfer_availability(ctx: ExceptionContext, sku: str) -> dict:
    if sku not in ctx.dc2.index:
        return {"sku": sku, "available_units": 0.0}
    d = ctx.dc2.loc[sku]
    return {
        "sku": sku,
        "warehouse": d.warehouse,
        "available_units": max(float(d.available_units) - ctx.reserved_transfer.get(sku, 0.0), 0.0),
        "transfer_weeks": int(d.transfer_weeks),
        "cost_per_unit": float(d.cost_per_unit),
    }


def simulate_stockout_impact(
    ctx: ExceptionContext, sku: str, quantity: float = 0, arrival_week: int | None = None
) -> dict:
    base = ctx.lost_units(sku)
    out = {
        "sku": sku,
        "lost_units_current_plan": round(base, 1),
        "lost_margin_current_plan": ctx.margin(sku, base),
    }
    if quantity and arrival_week:
        week = max(int(arrival_week), 1)
        with_supply = ctx.lost_units(sku, {week: float(quantity)})
        out |= {
            "lost_units_with_supply": round(with_supply, 1),
            "lost_margin_with_supply": ctx.margin(sku, with_supply),
            "units_protected": round(base - with_supply, 1),
        }
    return out


def simulate_budget_reallocation(
    ctx: ExceptionContext, amount: float, exclude_sku: str | None = None
) -> dict:
    """Routine POs that could be deferred to free `amount` beyond the remaining budget,
    least urgent first, with the sales their deferral would put at risk."""
    remaining = ctx.remaining_budget()
    shortfall = round(max(float(amount) - remaining, 0.0), 2)
    candidates = ctx.pos[
        ctx.pos.within_budget
        & (ctx.pos.status == "reorder")
        & ~ctx.pos.po_id.isin(ctx.reserved_pos)
        & (ctx.pos.sku != exclude_sku)
    ].copy()
    candidates["urgency"] = candidates.stockout_week.fillna(99)
    candidates = candidates.sort_values(["urgency", "value"], ascending=[False, False])
    chosen, freed, risk = [], 0.0, 0.0
    for r in candidates.itertuples():
        if freed >= shortfall:
            break
        chosen.append(r.po_id)
        freed += float(r.value)
        risk += ctx.lost_units(r.sku, include_po=False) - ctx.lost_units(r.sku)
    return {
        "amount": round(float(amount), 2),
        "remaining_budget": remaining,
        "shortfall": shortfall,
        "feasible": freed >= shortfall,
        "defer_po_ids": chosen,
        "freed_value": round(freed, 2),
        "lost_units_from_deferral": round(risk, 1),
    }


def _check_deferrals(ctx: ExceptionContext, ids: list[str], sku: str) -> tuple[float, float, list[str]]:
    """Value freed by deferring routine orders, the margin their deferral puts at risk, and any
    reasons the deferral is not allowed."""
    reasons, freed, at_risk = [], 0.0, 0.0
    if len(set(ids)) < len(ids):
        reasons.append("an order is listed more than once in defer_po_ids")
    for po_id in dict.fromkeys(ids):
        rows = ctx.pos[ctx.pos.po_id == po_id]
        if rows.empty:
            reasons.append(f"{po_id} is not a purchase order in this cycle")
            continue
        r = rows.iloc[0]
        if r.sku == sku:
            reasons.append(f"{po_id} is the order for the exception SKU itself")
        elif r.status != "reorder" or not r.within_budget:
            reasons.append(f"{po_id} is not a funded routine order and cannot be deferred")
        elif po_id in ctx.reserved_pos:
            reasons.append(f"{po_id} is already deferred to fund another exception")
        else:
            freed += float(r.value)
            extra_lost = ctx.lost_units(r.sku, include_po=False) - ctx.lost_units(r.sku)
            at_risk += ctx.margin(r.sku, extra_lost)
    return freed, at_risk, reasons


def _funding_reasons(ctx: ExceptionContext, spend: float, freed: float) -> list[str]:
    if spend <= ctx.remaining_budget() + freed:
        return []
    return [
        f"spend {spend:,.0f} exceeds remaining budget {ctx.remaining_budget():,.0f} "
        f"plus {freed:,.0f} freed by deferrals"
    ]


def check_policy(rec: Recommendation, exc: dict, ctx: ExceptionContext) -> PolicyResult:
    """Recompute quantity, spend, cost and protected sales from the data, and accept the
    proposal only if it is feasible, funded and pays for itself in protected margin."""
    sku = exc["sku"]
    if rec.exception_id != exc["exception_id"]:
        return PolicyResult(
            "rejected", [f"recommendation is for {rec.exception_id}, not {exc['exception_id']}"]
        )
    if rec.action == "escalate":
        return PolicyResult("escalated", [rec.rationale or "escalated by investigator"])

    if rec.defer_po_ids and rec.action != "alternate_supplier":
        return PolicyResult("rejected", ["only an alternate-supplier order may defer routine orders"])

    lost_now = ctx.lost_units(sku)
    reasons: list[str] = []

    if rec.action == "hold":
        # Keeping the plan spends nothing, but is only accepted where it does not knowingly
        # leave projected lost sales, unless recent sales show the forecast is overstated.
        if lost_now > 0 and not ctx.is_overstated(sku):
            return PolicyResult("rejected", [f"holding leaves {lost_now:.0f} units of projected lost sales"])
        if ctx.is_spike(sku):
            return PolicyResult(
                "rejected", ["recent sales are well above forecast; a planner must confirm the spike first"]
            )
        return PolicyResult("needs_approval" if lost_now > 0 else "auto_approved", [])

    if rec.action == "transfer":
        t = check_transfer_availability(ctx, sku)
        qty = rec.quantity
        if qty <= 0:
            reasons.append("transfer quantity must be positive")
        if qty > t["available_units"]:
            reasons.append(
                f"transfer of {qty} exceeds {t['available_units']:.0f} units free at the warehouse"
            )
        if qty > math.ceil(lost_now):
            reasons.append(f"transfer of {qty} exceeds the {lost_now:.0f} units of projected lost sales")
        if reasons:
            return PolicyResult("rejected", reasons)
        week = int(t["transfer_weeks"])
        protected = lost_now - ctx.lost_units(sku, {week: qty})
        cost = round(qty * t["cost_per_unit"], 2)
        if protected <= 0:
            return PolicyResult("rejected", ["transfer arrives too late to reduce projected lost sales"])
        if cost > ctx.margin(sku, protected):
            return PolicyResult("rejected", [f"transfer cost {cost:,.0f} exceeds the margin it protects"])
        if cost <= ctx.transfer_auto_limit:
            return PolicyResult("auto_approved", [], qty, 0.0, 0.0, cost, round(protected, 1), week)
        return PolicyResult("needs_approval", [], qty, 0.0, 0.0, cost, round(protected, 1), week)

    if rec.action == "alternate_supplier":
        match = ctx.suppliers[(ctx.suppliers.sku == sku) & (ctx.suppliers.supplier == rec.supplier)]
        if match.empty:
            return PolicyResult("rejected", [f"{rec.supplier} is not an alternative supplier for {sku}"])
        s = match.iloc[0]
        moq, qty = int(s.moq), rec.quantity
        if qty <= 0 or qty % moq:
            reasons.append(f"quantity {qty} is not a positive multiple of MOQ {moq}")
        if qty > int(s.capacity_units):
            reasons.append(f"quantity {qty} exceeds supplier capacity {int(s.capacity_units)}")
        # The primary order still arrives later, so the alternative order only bridges the gap.
        if qty > math.ceil(lost_now / moq) * moq:
            reasons.append(f"quantity {qty} exceeds the {lost_now:.0f} units of projected lost sales")
        spend = round(qty * float(s.unit_cost), 2)
        freed, at_risk, defer_reasons = _check_deferrals(ctx, rec.defer_po_ids, sku)
        reasons += defer_reasons + _funding_reasons(ctx, spend, freed)
        if reasons:
            return PolicyResult("rejected", reasons)
        week = int(s.lead_time_weeks)
        protected = lost_now - ctx.lost_units(sku, {week: qty})
        if protected <= 0:
            return PolicyResult("rejected", ["order arrives too late to reduce projected lost sales"])
        premium = qty * (float(s.unit_cost) - float(ctx.skus.loc[sku, "unit_cost"]))
        if premium + at_risk > ctx.margin(sku, protected):
            return PolicyResult(
                "rejected",
                [
                    f"supplier premium {premium:,.0f} plus {at_risk:,.0f} margin put at risk by deferrals "
                    f"exceeds the {ctx.margin(sku, protected):,.0f} margin protected"
                ],
            )
        return PolicyResult(
            "needs_approval", [], qty, spend, freed, round(premium, 2), round(protected, 1), week
        )

    return PolicyResult("rejected", [f"unknown action {rec.action}"])


def reserve(ctx: ExceptionContext, rec: Recommendation, result: PolicyResult, sku: str) -> None:
    """Hold the stock, budget and deferrals a proposal relies on, so later proposals in the same
    cycle cannot count on them too."""
    if result.outcome not in ("auto_approved", "needs_approval"):
        return
    if rec.action == "transfer":
        ctx.reserved_transfer[sku] = ctx.reserved_transfer.get(sku, 0.0) + result.quantity
    ctx.reserved_pos |= set(rec.defer_po_ids)
    ctx.committed += result.spend - result.freed


def smallest_order(need: float, moq: int, capacity: int | None) -> int:
    qty = int(math.ceil(max(need, 1.0) / moq) * moq)
    if capacity is not None and qty > capacity:
        qty = int(capacity // moq * moq)
    return qty
