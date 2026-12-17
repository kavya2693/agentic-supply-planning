"""Offline evaluation of the forecaster and the ordering policy.

- Rolling-origin backtest: P50/P90 models retrained at several origins, scored against
  seasonal-naive and 4-week-average baselines, with the target-week promo flags known
  (as in training) and set to 0 (as in the production forecast).
- WAPE per SKU family, averaged over origins.
- Stress scenarios: the deterministic tools rerun on the current forecast with a cut budget,
  a supplier delay or a demand spike.
- Policy simulation: the tools replayed every review period over held-out history, measuring
  the fill rate actually achieved against actual sales instead of the forecast.

Run with `supply-planning-eval --domain all`; results go to outputs/<domain>/evaluation.json."""

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import tools
from .config import AUTO_APPROVE_LIMIT, HORIZON, OUT, REVIEW_WEEKS, SEED
from .data import load
from .domains import DOMAINS
from .forecast import _features, _fit, _panel, _training_set, load_forecast, wape

Models = dict[int, tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]]

METRICS = ["wape_model_p50", "wape_seasonal_naive", "wape_moving_avg_4wk", "bias_p50", "p90_coverage"]
MIN_TRAIN_ORIGIN = 52 + HORIZON  # _training_set needs a year of lags before its first target


@dataclass
class Panel:
    domain: str
    units: np.ndarray  # SKU x week
    promo: np.ndarray  # SKU x week, 0/1
    sku_ids: np.ndarray
    weeks: pd.DatetimeIndex
    meta: pd.DataFrame  # SKU master rows aligned with units


def prepare(skus: pd.DataFrame, sales: pd.DataFrame, domain: str, n_skus: int | None = None) -> Panel:
    """Pivot sales into the forecaster's matrices, optionally on a seeded random SKU sample."""
    if n_skus is not None and n_skus < skus.sku.nunique():
        rng = np.random.default_rng(SEED)
        keep = rng.choice(np.sort(skus.sku.unique()), n_skus, replace=False)
        sales = sales[sales.sku.isin(keep)]
    units, promo, sku_ids, weeks = _panel(sales)
    meta = skus.set_index("sku").loc[sku_ids].reset_index()
    return Panel(domain, units, promo, sku_ids, pd.DatetimeIndex(weeks), meta)


def backtest_origins(panel: Panel, n_origins: int = 6, step: int = 4) -> list[int]:
    """Origins `step` weeks apart; the last is the single holdout origin used by forecast.py."""
    last = panel.units.shape[1] - 1 - HORIZON
    origins = [last - step * k for k in range(n_origins - 1, -1, -1)]
    if origins[0] < MIN_TRAIN_ORIGIN:
        raise ValueError(f"first origin {origins[0]} leaves too little history; use fewer origins")
    return origins


def fit_origins(panel: Panel, origins: list[int]) -> Models:
    """P50 and P90 models per origin, trained only on targets up to that origin."""
    models: Models = {}
    for o in origins:
        x, y = _training_set(panel.units, panel.promo, panel.meta, panel.weeks, o)
        models[o] = (_fit(x, y, 0.5), _fit(x, y, 0.9))
    return models


def _predict(panel: Panel, models: Models, model_origin: int, origin: int, known_promo: bool):
    m50, m90 = models[model_origin]
    x = _features(panel.units, panel.promo, panel.meta, origin, panel.weeks, None if known_promo else 0)
    feats = x.drop(columns="row")
    return x, np.asarray(m50.predict(feats)).clip(0), np.asarray(m90.predict(feats)).clip(0)


def _scores(actual: np.ndarray, p50: np.ndarray, p90: np.ndarray, x: pd.DataFrame) -> dict[str, float]:
    return {
        "wape_model_p50": wape(actual, p50),
        "wape_seasonal_naive": wape(actual, x.lag52_target.to_numpy()),
        "wape_moving_avg_4wk": wape(actual, x.mean4.to_numpy()),
        "bias_p50": float((p50 - actual).sum() / max(actual.sum(), 1e-9)),
        "p90_coverage": float((actual <= p90).mean()),
    }


def _rounded(d: dict[str, Any]) -> dict[str, Any]:
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}


def rolling_backtest(panel: Panel, models: Models) -> dict[str, Any]:
    """Score each origin's models on the HORIZON weeks after that origin."""
    rows: dict[str, list[dict[str, Any]]] = {"known_promo": [], "no_promo": []}
    fam_rows = []
    families = panel.meta.family.to_numpy()
    for o in sorted(models):
        for variant in rows:
            x, p50, p90 = _predict(panel, models, o, o, known_promo=variant == "known_promo")
            r, h = x.row.to_numpy(), x.h.to_numpy()
            actual = panel.units[r, o + h]
            week = str(panel.weeks[o].date())
            rows[variant].append({"origin": o, "origin_week": week} | _rounded(_scores(actual, p50, p90, x)))
            for fam in np.unique(families):
                sel = families[r] == fam
                fam_rows.append(
                    {
                        "family": fam,
                        "origin": o,
                        "variant": variant,
                        "units": float(actual[sel].sum()),
                        "wape_model_p50": wape(actual[sel], p50[sel]),
                        "wape_seasonal_naive": wape(actual[sel], x.lag52_target.to_numpy()[sel]),
                    }
                )
    out: dict[str, Any] = {
        v: {"origins": r, "average": _rounded(pd.DataFrame(r)[METRICS].mean().to_dict())}
        for v, r in rows.items()
    }
    fam = pd.DataFrame(fam_rows).pivot_table(
        index="family", columns="variant", values=["wape_model_p50", "wape_seasonal_naive", "units"]
    )
    out["families"] = [
        _rounded(
            {
                "family": f,
                "weekly_units": float(fam.loc[f, ("units", "known_promo")] / HORIZON),
                "wape_model_p50": float(fam.loc[f, ("wape_model_p50", "known_promo")]),
                "wape_model_p50_no_promo": float(fam.loc[f, ("wape_model_p50", "no_promo")]),
                "wape_seasonal_naive": float(fam.loc[f, ("wape_seasonal_naive", "known_promo")]),
            }
        )
        for f in fam.sort_values(("wape_model_p50", "known_promo"), ascending=False).index
    ]
    return out


def _plan(skus, inv, fc, limit: float, budget: float):
    health = tools.inventory_health(skus, inv, fc)
    pos = tools.propose_purchase_orders(skus, health, budget)
    # An empty proposal leaves within_budget as object dtype, which np.select rejects.
    pos = tools.route_approvals(pos.astype({"within_budget": bool}), limit)
    return health, pos


def _scenario(name: str, skus, inv, fc, limit: float, budget: float) -> dict[str, Any]:
    health, pos = _plan(skus, inv, fc, limit, budget)
    kpis = tools.supply_chain_kpis(skus, inv, fc, health, pos, budget)
    counts = health.status.value_counts()
    return {
        "scenario": name,
        "critical": int(counts.get("critical", 0)),
        "reorder": int(counts.get("reorder", 0)),
        "pos_total": len(pos),
        "pos_deferred_budget": int((pos.route == "deferred_budget").sum()),
        "touchless_po_rate": kpis.get("touchless_po_rate", 0.0),
        "budget": round(budget),
        "funded_value": round(float(pos[pos.within_budget].value.sum())),
        "fill_rate_no_action": kpis["fill_rate_no_action"],
        "fill_rate_with_approved": kpis.get("fill_rate_with_approved", kpis["fill_rate_no_action"]),
        "fill_rate_if_pending_approved": kpis.get(
            "fill_rate_if_pending_approved", kpis["fill_rate_no_action"]
        ),
    }


def stress_scenarios(
    skus: pd.DataFrame,
    inv: pd.DataFrame,
    fc: pd.DataFrame,
    domain: str,
    delay_weeks: int = 2,
    spike: float = 0.3,
) -> list[dict[str, Any]]:
    """Rerun the planning tools on the current forecast under budget, supply and demand shocks.

    Supplier delay adds `delay_weeks` to the lead time of every SKU from the source with the
    longest mean lead time, and to the ETA of its open orders. Demand spike scales P50 and P90
    of the family with the most forecast units; the cycle budget is recomputed from that
    forecast, as the tools would do."""
    limit = AUTO_APPROVE_LIMIT[domain]
    budget = tools.cycle_budget(skus, fc)
    rows = [_scenario("baseline", skus, inv, fc, limit, budget)]
    for factor in (0.75, 0.5, 0.25):
        rows.append(_scenario(f"budget_x{factor}", skus, inv, fc, limit, budget * factor))

    slow = skus.groupby("source").lead_time_weeks.mean().idxmax()
    delayed = skus.source == slow
    skus_d = skus.assign(lead_time_weeks=skus.lead_time_weeks + delay_weeks * delayed)
    open_delayed = inv.sku.isin(skus.sku[delayed]) & (inv.on_order > 0)
    inv_d = inv.assign(on_order_eta_weeks=inv.on_order_eta_weeks + delay_weeks * open_delayed)
    rows.append(_scenario("supplier_delay", skus_d, inv_d, fc, limit, budget) | {"shocked": slow})

    units = fc.merge(skus[["sku", "family"]], on="sku").groupby("family").p50.sum()
    top = units.idxmax()
    hit = fc.sku.isin(skus.sku[skus.family == top])
    scale = np.where(hit, 1 + spike, 1.0)
    fc_s = fc.assign(p50=fc.p50 * scale, p90=fc.p90 * scale)
    spiked = _scenario("demand_spike", skus, inv, fc_s, limit, tools.cycle_budget(skus, fc_s))
    rows.append(spiked | {"shocked": top})
    return rows


def _forecast_at(panel: Panel, models: Models, origin: int) -> pd.DataFrame:
    model_origin = max(o for o in models if o <= origin)
    x, p50, p90 = _predict(panel, models, model_origin, origin, known_promo=False)
    fc = pd.DataFrame(
        {"sku": panel.sku_ids[x.row.to_numpy()], "week_ahead": x.h.to_numpy(), "p50": p50.round(1)}
    )
    fc["p90"] = np.maximum(p90.round(1), fc.p50)
    return fc


def _projected_fill_exact(
    sku_ids: np.ndarray, health: pd.DataFrame, fc: pd.DataFrame, on_hand: np.ndarray, pipe: np.ndarray
) -> float:
    """supply_chain_kpis' projection with every pipeline arrival in its own week."""
    p50 = fc.pivot(index="sku", columns="week_ahead", values="p50").loc[sku_ids].to_numpy()
    window = health.set_index("sku").protection_weeks.loc[sku_ids].to_numpy(int)
    unmet = demand = 0.0
    for i, w in enumerate(window):
        arrivals = {h: float(q) for h, q in enumerate(pipe[i, :w], start=1) if q}
        unmet += tools.project_stock(on_hand[i], 0, 0, p50[i, :w], arrivals)[1]
        demand += float(p50[i, :w].sum())
    return round(1 - unmet / max(demand, 1e-9), 3)


def simulate_policy(panel: Panel, models: Models, weeks: int = 24) -> dict[str, Any]:
    """Replay the ordering policy over the last `weeks` weeks of history.

    Assumptions:
    - Every REVIEW_WEEKS weeks the tools plan from a forecast made at that week with promo
      flags set to 0, as in production. The forecast reuses the latest model whose training
      origin is at or before the cycle week (one is trained if none exists), so no model sees
      sales after the week it plans for.
    - Stock starts at each SKU's order-up-to level from the first cycle's forecast, with
      nothing on order.
    - Auto-approved and pending POs are placed; POs deferred by budget are dropped and the
      need is re-evaluated next cycle. An order placed at the end of week c is available for
      sales in week c + lead_time_weeks.
    - Actual sales units are demand. Demand beyond stock on hand is lost, not backordered.
    - The tools hold one open order per SKU, so the pipeline is passed as its total quantity
      at the quantity-weighted mean arrival week.

    The projected fill rate is what supply_chain_kpis reported at each cycle
    (fill_rate_if_pending_approved, P50 demand over each SKU's protection window). The same
    projection is repeated with every pipeline arrival in its own week, which separates the
    one-open-order approximation from forecast and policy error. The realised fill rate is
    units sold over actual demand in the simulated weeks; the second-half figure excludes the
    weeks served mostly by the starting stock."""
    models = dict(models)
    demand_hist, skus = panel.units, panel.meta
    n, n_weeks = demand_hist.shape
    start = n_weeks - 1 - weeks
    if not any(o <= start for o in models):
        models |= fit_origins(panel, [start])
    limit = AUTO_APPROVE_LIMIT[panel.domain]
    lead = skus.lead_time_weeks.to_numpy(int)
    cost = skus.unit_cost.to_numpy(float)
    arrivals = np.zeros((n, n_weeks + int(lead.max()) + 1))
    empty = pd.DataFrame({"sku": panel.sku_ids, "on_hand": 0.0, "on_order": 0.0, "on_order_eta_weeks": 0})

    fc = _forecast_at(panel, models, start)
    health = tools.inventory_health(skus, empty, fc).set_index("sku").loc[panel.sku_ids]
    on_hand = health.order_up_to.to_numpy(float)

    cycles, served_total, demand_total, stock_weeks = [], 0.0, 0.0, []
    placed_total, units_total, deferred_total = 0, 0.0, 0
    for c in range(start, n_weeks - 1, REVIEW_WEEKS):
        if c > start:
            fc = _forecast_at(panel, models, c)
        pipe = arrivals[:, c + 1 :]
        on_order = pipe.sum(1)
        weighted_eta = (pipe * np.arange(1, pipe.shape[1] + 1)).sum(1) / np.maximum(on_order, 1e-9)
        inv = empty.assign(
            on_hand=on_hand,
            on_order=on_order,
            on_order_eta_weeks=np.where(on_order > 0, np.maximum(np.rint(weighted_eta), 1), 0).astype(int),
        )
        budget = tools.cycle_budget(skus, fc)
        health, pos = _plan(skus, inv, fc, limit, budget)
        kpis = tools.supply_chain_kpis(skus, inv, fc, health, pos, budget)
        placed = pos[pos.decision.isin(["approved", "pending"])]
        idx = pd.Index(panel.sku_ids).get_indexer(placed.sku)
        np.add.at(arrivals, (idx, c + lead[idx]), placed.qty.to_numpy(float))
        exact = _projected_fill_exact(panel.sku_ids, health, fc, on_hand, arrivals[:, c + 1 :])

        served = demand = 0.0
        for w in range(c + 1, min(c + REVIEW_WEEKS, n_weeks - 1) + 1):
            on_hand += arrivals[:, w]
            sold = np.minimum(on_hand, demand_hist[:, w])
            on_hand -= sold
            served, demand = served + sold.sum(), demand + demand_hist[:, w].sum()
            stock_weeks.append((on_hand.sum(), demand_hist[:, w].sum(), (on_hand * cost).sum()))
        served_total, demand_total = served_total + served, demand_total + demand
        placed_total += len(placed)
        units_total += float(placed.qty.sum())
        deferred = int((pos.decision == "deferred").sum())
        deferred_total += deferred
        counts = health.status.value_counts()
        cycles.append(
            {
                "origin": c,
                "origin_week": str(panel.weeks[c].date()),
                "critical": int(counts.get("critical", 0)),
                "reorder": int(counts.get("reorder", 0)),
                "pos_placed": len(placed),
                "pos_deferred_budget": deferred,
                "projected_fill_rate": kpis.get("fill_rate_if_pending_approved", kpis["fill_rate_no_action"]),
                "projected_fill_rate_exact_pipeline": exact,
                "realised_fill_rate": round(served / max(demand, 1e-9), 3),
                "served_units": round(served),
                "demand_units": round(demand),
            }
        )
    stock = np.array(stock_weeks)
    late = cycles[len(cycles) // 2 :]
    late_fill = sum(c["served_units"] for c in late) / max(sum(c["demand_units"] for c in late), 1)
    return {
        "weeks": weeks,
        "skus": n,
        "cycles": cycles,
        "orders_placed": placed_total,
        "units_ordered": round(units_total),
        "pos_deferred_budget": deferred_total,
        "realised_fill_rate": round(served_total / max(demand_total, 1e-9), 3),
        "realised_fill_rate_second_half": round(late_fill, 3),
        "projected_fill_rate": round(float(np.mean([c["projected_fill_rate"] for c in cycles])), 3),
        "projected_fill_rate_exact_pipeline": round(
            float(np.mean([c["projected_fill_rate_exact_pipeline"] for c in cycles])), 3
        ),
        "avg_weeks_of_cover": round(float(stock[:, 0].mean() / max(stock[:, 1].mean(), 1e-9)), 1),
        "avg_stock_value": round(float(stock[:, 2].mean())),
    }


def evaluate(
    domain: str, n_origins: int = 6, step: int = 4, sim_weeks: int = 24, n_skus: int | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    skus, sales, inv = load(domain)
    panel = prepare(skus, sales, domain, n_skus)
    models = fit_origins(panel, backtest_origins(panel, n_origins, step))
    result = {
        "domain": domain,
        "skus": len(panel.sku_ids),
        "horizon_weeks": HORIZON,
        "backtest": rolling_backtest(panel, models),
    }
    fc, _ = load_forecast(skus, sales, domain)
    result["stress"] = stress_scenarios(skus, inv, fc, domain)
    result["simulation"] = simulate_policy(panel, models, sim_weeks)
    result["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    return result


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def to_markdown(result: dict[str, Any]) -> str:
    bt, sim = result["backtest"], result["simulation"]
    cols = ["origin_week", *METRICS]
    averages = [{"origin_week": f"average, {v}"} | bt[v]["average"] for v in ("known_promo", "no_promo")]
    parts = [
        f"## {result['domain']} ({result['skus']} SKUs, {result['horizon_weeks']}-week horizon)",
        "### Rolling backtest, promotions known",
        _table(bt["known_promo"]["origins"], cols),
        "### Rolling backtest, promotions unknown (promo = 0)",
        _table(bt["no_promo"]["origins"], cols),
        "### Averages over origins",
        _table(averages, cols),
        "### WAPE by family (average over origins)",
        _table(
            bt["families"],
            ["family", "weekly_units", "wape_model_p50", "wape_model_p50_no_promo", "wape_seasonal_naive"],
        ),
        "### Stress scenarios (current forecast)",
        _table(
            result["stress"],
            [
                "scenario",
                "critical",
                "reorder",
                "pos_total",
                "pos_deferred_budget",
                "touchless_po_rate",
                "budget",
                "fill_rate_with_approved",
                "fill_rate_if_pending_approved",
            ],
        ),
        f"### Policy simulation, last {sim['weeks']} weeks",
        _table(
            sim["cycles"],
            [
                "origin_week",
                "critical",
                "reorder",
                "pos_placed",
                "pos_deferred_budget",
                "projected_fill_rate",
                "projected_fill_rate_exact_pipeline",
                "realised_fill_rate",
            ],
        ),
        f"Realised fill rate {sim['realised_fill_rate']} ({sim['realised_fill_rate_second_half']} in the "
        f"second half); mean projected {sim['projected_fill_rate']} "
        f"({sim['projected_fill_rate_exact_pipeline']} with the exact pipeline); "
        f"{sim['orders_placed']} POs placed, {sim['pos_deferred_budget']} deferred; "
        f"average cover {sim['avg_weeks_of_cover']} weeks.",
    ]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Backtest the forecaster and stress-test the ordering policy.")
    ap.add_argument("--domain", choices=[*sorted(DOMAINS), "all"], default="all")
    ap.add_argument("--origins", type=int, default=6, help="rolling forecast origins")
    ap.add_argument("--step", type=int, default=4, help="weeks between origins")
    ap.add_argument("--sim-weeks", type=int, default=24, help="history replayed by the policy simulation")
    ap.add_argument("--skus", type=int, default=None, help="evaluate a random SKU sample")
    args = ap.parse_args(argv)
    for domain in sorted(DOMAINS) if args.domain == "all" else [args.domain]:
        result = evaluate(domain, args.origins, args.step, args.sim_weeks, args.skus)
        out = OUT / domain
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.json").write_text(json.dumps(result, indent=2))
        print(to_markdown(result))
        print(f"Wrote {out / 'evaluation.json'} in {result['runtime_seconds']}s\n")


if __name__ == "__main__":
    main()
