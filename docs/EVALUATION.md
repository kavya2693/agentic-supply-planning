# Evaluation

How well the forecaster and the ordering policy hold up beyond the single 12-week holdout
in `forecast.py`. All numbers below come from one run of

```bash
uv run supply-planning-eval --domain all --origins 6
```

on the seeded synthetic data (800 SKUs per range, 156 weeks). The run takes about 55 seconds
per domain and writes `outputs/<domain>/evaluation.json`. Code: `src/supply_planning/evaluation.py`.

## Methods

Rolling-origin backtest. Six forecast origins, 4 weeks apart; the last is the holdout origin
used by `forecast.py` (week T-1-12), so its row reproduces `forecast_metrics.json`. At each
origin the P50 and P90 models are retrained on targets up to that origin and scored on the
next 12 weeks for every SKU. Baselines: seasonal naive (same week last year) and the average
of the last 4 weeks. Averages are the plain mean over origins.

Promotion knowledge. Training always uses the target-week promo flag. The backtest is scored
twice with the same models: with the actual promo flags of the target weeks ("known"), which is
how `forecast.py` backtests, and with the flag set to 0 ("unknown"), which is what the
production forecast does because no promo plan is loaded.

Stress scenarios. The deterministic tools (`inventory_health`, `cycle_budget`,
`propose_purchase_orders`, `route_approvals` with `AUTO_APPROVE_LIMIT[domain]`,
`supply_chain_kpis`) are rerun on the current forecast and stock snapshot:

- budget x0.75, x0.5 and x0.25 of the cycle budget;
- supplier delay: +2 weeks lead time for every SKU from the source with the longest mean lead
  time, and +2 weeks on the ETA of its open orders;
- demand spike: P50 and P90 x1.3 for the family with the most forecast units. The cycle
  budget is recomputed from the spiked forecast, as the tool would do.

Fill rates in this section are the tools' projections: P50 demand over each SKU's protection
window (lead time + review period), with approved orders, and with pending orders approved too.

Policy simulation. The planning cycle is replayed over the last 24 weeks of history:

- every 2 weeks the tools plan from a forecast made at that week, with promo flags set to 0
  as in production. The forecast reuses the latest backtest model trained at or before that
  week, so no model sees later sales;
- stock starts at each SKU's order-up-to level from the first cycle's forecast, nothing on order;
- auto-approved and pending POs are placed; POs deferred by budget are dropped and
  re-evaluated next cycle;
- an order placed at the end of week c is available for sales in week c + lead time;
- actual weekly sales are the demand; demand beyond stock on hand is lost;
- the tools model one open order per SKU, so the pipeline is passed to them as its total
  quantity at the quantity-weighted mean arrival week.

Realised fill rate is units sold over actual demand. It is compared with the projected fill
rate `supply_chain_kpis` reported at each cycle (`fill_rate_if_pending_approved`), and with
the same projection recomputed with each pipeline arrival in its own week.

## Forecast accuracy

Averages over the six origins (2026-02-09 to 2026-06-29):

| | Retail, promo known | Retail, promo unknown | Lubricants, promo known | Lubricants, promo unknown |
|---|---|---|---|---|
| WAPE, model P50 | 8.4% | 11.9% | 17.8% | 20.0% |
| WAPE, seasonal naive | 19.5% | 19.5% | 27.8% | 27.8% |
| WAPE, 4-week average | 21.2% | 21.2% | 26.3% | 26.3% |
| Bias, P50 | -0.2% | -4.9% | -1.3% | -4.5% |
| P90 coverage | 89.4% | 81.4% | 89.0% | 85.7% |

Per origin, model P50 WAPE:

| Origin | Retail, known | Retail, unknown | Lubricants, known | Lubricants, unknown |
|---|---|---|---|---|
| 2026-02-09 | 8.2% | 11.8% | 17.5% | 19.8% |
| 2026-03-09 | 8.3% | 11.6% | 17.2% | 19.3% |
| 2026-04-06 | 8.2% | 11.8% | 17.3% | 19.5% |
| 2026-05-04 | 8.5% | 12.2% | 17.7% | 20.1% |
| 2026-06-01 | 8.6% | 12.3% | 18.7% | 20.9% |
| 2026-06-29 | 8.4% | 11.9% | 18.2% | 20.5% |

The model beats both baselines at every origin, in both variants. The single-holdout figures
in the README (8.4% and 18.2%) sit inside a narrow range across origins (8.2 to 8.6%,
17.2 to 18.7%), so they are not a lucky split.

The known-promo backtest overstates production accuracy. With the flag at 0, WAPE rises by
3.5 points in retail and 2.2 in lubricants, the forecast under-shoots by about 5%, and P90
coverage drops below the 90% target (81% in retail). Retail is hit harder because its
channels run promotions in 10 to 14% of weeks against 2 to 8% in lubricants.

## Accuracy by family

Model P50 WAPE averaged over origins, worst first.

Retail:

| Family | Weekly units | Promo known | Promo unknown | Seasonal naive |
|---|---|---|---|---|
| Electronics Accessories | 1,289 | 18.9% | 21.8% | 31.2% |
| Home & Kitchen | 2,409 | 15.3% | 18.6% | 27.6% |
| Baby & Kids | 2,967 | 12.8% | 15.8% | 23.8% |
| Personal Care | 5,557 | 11.0% | 14.3% | 21.2% |
| Household Cleaning | 4,572 | 10.4% | 13.6% | 22.5% |
| Fresh Produce | 16,812 | 8.1% | 11.7% | 19.9% |
| Dairy & Bakery | 23,472 | 7.7% | 11.3% | 18.3% |
| Beverages | 28,670 | 7.5% | 11.1% | 18.5% |
| Snacks & Confectionery | 19,061 | 7.2% | 10.9% | 18.6% |

Lubricants:

| Family | Weekly units | Promo known | Promo unknown | Seasonal naive |
|---|---|---|---|---|
| Hydraulic Oil | 1,013 | 63.7% | 64.7% | 75.3% |
| Engine Oil - Heavy Duty | 2,715 | 48.1% | 49.5% | 59.5% |
| Industrial Grease | 497 | 46.3% | 46.6% | 58.5% |
| Gear Oil | 1,492 | 27.3% | 29.3% | 41.4% |
| Engine Oil - Passenger Car | 14,570 | 14.3% | 16.9% | 24.7% |
| Motorcycle Oil | 14,319 | 10.3% | 12.5% | 19.1% |

Error concentrates in slow, intermittent lines. In lubricants the three worst families sell
mostly through the B2B channel, where the generator drops about 45% of weeks and inflates the
rest (large irregular account orders); at 46 to 64% WAPE these are close to unforecastable
week by week, and their stock depends on safety stock rather than on the P50. The headline
WAPE is volume-weighted and is carried by the two high-volume engine-oil families.

## Stress scenarios

Current forecast and stock snapshot. Fill rates are projections over the protection window.

Retail (auto-approve limit 5,000):

| Scenario | Critical | Reorder | POs | Deferred by budget | Touchless | Budget | Fill, approved | Fill, pending approved |
|---|---|---|---|---|---|---|---|---|
| Baseline | 23 | 202 | 223 | 0 | 88.3% | 742,000 | 96.7% | 99.1% |
| Budget x0.75 | 23 | 202 | 223 | 0 | 88.3% | 556,500 | 96.7% | 99.1% |
| Budget x0.5 | 23 | 202 | 223 | 0 | 88.3% | 371,000 | 96.7% | 99.1% |
| Budget x0.25 | 23 | 202 | 223 | 3 | 87.4% | 185,500 | 96.7% | 99.0% |
| Supplier delay (Imported) | 36 | 207 | 241 | 0 | 83.8% | 742,000 | 95.9% | 98.5% |
| Demand spike (Beverages) | 29 | 204 | 231 | 0 | 86.6% | 773,000 | 95.4% | 98.7% |

Lubricants (auto-approve limit 15,000):

| Scenario | Critical | Reorder | POs | Deferred by budget | Touchless | Budget | Fill, approved | Fill, pending approved |
|---|---|---|---|---|---|---|---|---|
| Baseline | 93 | 376 | 466 | 46 | 65.7% | 2,202,000 | 94.9% | 98.6% |
| Budget x0.75 | 93 | 376 | 466 | 159 | 42.7% | 1,651,500 | 94.7% | 98.4% |
| Budget x0.5 | 93 | 376 | 466 | 264 | 22.7% | 1,101,000 | 94.2% | 97.9% |
| Budget x0.25 | 93 | 376 | 466 | 395 | 0.0% | 550,500 | 91.0% | 93.5% |
| Supplier delay (Imported finished goods) | 125 | 360 | 481 | 92 | 51.6% | 2,202,000 | 92.9% | 96.8% |
| Demand spike (Engine Oil - Passenger Car) | 128 | 370 | 496 | 98 | 51.2% | 2,411,000 | 91.3% | 97.4% |

- Retail orders need 200,891 of a 742,000 cap, so the budget only binds below about 27% of
  the cap. Lubricants is already at its cap in the baseline.
- Cutting the lubricants budget in half defers 264 of 466 POs but lowers the projected fill
  rate by less than one point, because critical items are funded first and most deferred
  reorders still have stock for the protection window. At x0.25, 22 of the 93 critical orders
  go unfunded and the projection drops to 91.0%.
- Touchless rate counts deferred POs in the denominator, so it falls mechanically with the
  budget; it is not a measure of planner workload in those rows.
- A 2-week delay on the slowest source adds 13 critical SKUs in retail and 32 in lubricants,
  and doubles lubricants deferrals (46 to 92) as longer protection windows and more expedites
  take more of the budget.
- The demand spike raises the budget with the forecast (742,000 to 773,000 in retail), so it
  does not test a fixed budget; in lubricants it still adds 52 deferrals.

## Projected versus realised fill rate

The fill rates above and in the README are projected against the P50 forecast. The policy
simulation measures what the same tools achieve against actual sales.

| | Retail | Lubricants |
|---|---|---|
| Cycles simulated (24 weeks) | 12 | 12 |
| POs placed / deferred by budget | 7,159 / 340 | 5,374 / 1,544 |
| Realised fill rate, all 24 weeks | 99.0% | 99.6% |
| Realised fill rate, last 12 weeks | 99.7% | 99.4% |
| Projected fill rate, mean over cycles (tools) | 97.1% | 96.4% |
| Projected, exact pipeline | 98.4% | 98.3% |
| Average stock on hand | 2.0 weeks of demand | 2.9 weeks of demand |

Per cycle, retail:

| Cycle week | Critical | Reorder | POs placed | Deferred | Projected | Projected, exact pipeline | Realised, next 2 weeks |
|---|---|---|---|---|---|---|---|
| 2026-04-06 | 0 | 398 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 2026-04-20 | 124 | 676 | 674 | 126 | 96.8% | 96.8% | 100.0% |
| 2026-05-04 | 175 | 560 | 611 | 123 | 95.3% | 95.3% | 100.0% |
| 2026-05-18 | 236 | 494 | 628 | 62 | 95.9% | 96.0% | 98.8% |
| 2026-06-01 | 213 | 508 | 668 | 9 | 94.5% | 96.3% | 95.4% |
| 2026-06-15 | 164 | 515 | 641 | 0 | 94.8% | 97.9% | 95.8% |
| 2026-06-29 | 126 | 552 | 643 | 0 | 97.0% | 99.5% | 99.1% |
| 2026-07-13 | 91 | 579 | 645 | 8 | 98.9% | 99.8% | 99.5% |
| 2026-07-27 | 92 | 595 | 661 | 12 | 98.7% | 99.9% | 99.9% |
| 2026-08-10 | 88 | 576 | 656 | 0 | 98.6% | 100.0% | 100.0% |
| 2026-08-24 | 131 | 544 | 666 | 0 | 97.9% | 99.9% | 99.6% |
| 2026-09-07 | 104 | 570 | 666 | 0 | 97.2% | 99.9% | 99.9% |

Per cycle, lubricants:

| Cycle week | Critical | Reorder | POs placed | Deferred | Projected | Projected, exact pipeline | Realised, next 2 weeks |
|---|---|---|---|---|---|---|---|
| 2026-04-06 | 0 | 397 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| 2026-04-20 | 78 | 654 | 616 | 106 | 100.0% | 100.0% | 99.8% |
| 2026-05-04 | 49 | 593 | 510 | 123 | 99.9% | 99.9% | 99.7% |
| 2026-05-18 | 75 | 548 | 521 | 86 | 99.4% | 99.8% | 99.8% |
| 2026-06-01 | 113 | 498 | 542 | 38 | 97.4% | 99.7% | 99.4% |
| 2026-06-15 | 132 | 451 | 486 | 57 | 95.8% | 99.8% | 99.7% |
| 2026-06-29 | 91 | 484 | 514 | 36 | 96.6% | 99.8% | 99.5% |
| 2026-07-13 | 87 | 515 | 533 | 46 | 96.9% | 99.9% | 99.3% |
| 2026-07-27 | 84 | 531 | 483 | 120 | 97.3% | 99.5% | 99.7% |
| 2026-08-10 | 90 | 585 | 496 | 164 | 96.8% | 98.7% | 99.9% |
| 2026-08-24 | 122 | 608 | 485 | 235 | 95.8% | 97.8% | 99.6% |
| 2026-09-07 | 226 | 520 | 188 | 533 | 81.3% | 84.8% | 98.5% |

What this shows:

- The projected fill rate is conservative. More than half of the gap to the realised rate comes
  from collapsing several open orders into one at a mean arrival week (the one-open-order
  data model in `tools.py`). The rest is structural: the projection covers lead time + review
  period with P50 demand and ignores orders the next cycles will place, while P90 safety stock
  absorbs most real variation.
- The projection is a planning signal, not a service-level estimate. It ranks risk correctly
  (the lubricants cycle on 2026-09-07 projects 81% because 533 POs are deferred), but its
  level should not be quoted as expected service.
- The retail dip to about 95% realised in June follows the 311 POs deferred in the first three
  cycles, when the empty starting pipeline had to be rebuilt within a 2.2-week budget, about
  one import lead time earlier. This is consistent with a warm-up effect of the starting
  state; the last 12 weeks realise 99.7%.
- The last lubricants cycle runs into the budget ahead of the festive season (weeks 40 to 46):
  long-lead SKUs need stock for a window that reaches into the season, while the budget is set
  from the next 4 weeks of demand. The simulation ends before those deferrals would show up as lost sales, so this
  cycle is a risk the run flags, not one it measures.
- Simulated stock settles at 2.0 to 2.9 weeks of demand, far below the snapshot's 49.8 and
  62.0 days DIO. The snapshot is generated with deliberate overstock; the policy itself runs lean.

## Investigation agent

Scenario suite, `uv run supply-planning-agent-eval --investigator llm --repeats 3`, run on
2026-12-17 with OpenAI `gpt-4.1-mini` at temperature 0, default limits. 27 investigations
(9 scenarios × 3) cost $0.082 in total: 146,318 input and 14,836 output tokens, median
latency 9.8 s per investigation, no fallback to rules. The rule-based playbook passes all 9
scenarios on the same inputs.

A run passes when the resolution is the expected one, the tools that establish it were called
before deciding, the first proposal passed policy, and the investigation finished within its
limits.

| Scenario | Expected | Model's resolution (3 runs) | First proposal passed policy | Passed |
|---|---|---|---|---|
| critical_stockout | transfer | alternate supplier ALT-1 ×3 | 3/3 | 0/3 |
| insufficient_budget | alternate supplier with deferrals | alternate supplier ALT-1 ×3 | 0/3 | 0/3 |
| supplier_delay | transfer | transfer ×3 | 3/3 | 3/3 |
| alternative_supplier_selection | alternate supplier ALT-2 | ALT-2 ×3 | 3/3 | 3/3 |
| inter_warehouse_transfer | transfer | transfer ×3 | 3/3 | 3/3 |
| conflicting_signals | hold or escalate | hold ×3 | 3/3 | 3/3 |
| excess_inventory | hold | hold ×3 | 3/3 | 3/3 |
| demand_spike | escalate | escalate ×3 | 0/3 | 0/3 |
| no_option_escalate | escalate | escalate ×3 | 0/3 | 0/3 |

| Metric | Value |
|---|---|
| Runs passed | 15 / 27 |
| Correct resolution | 88.9% |
| Evidence gathered before deciding | 100% |
| First proposal passed policy | 66.7% |
| Finished within step, token and cost limits | 100% |
| Mean tool calls per investigation | 8.1 |

What the failures were, from one further run of the three scenarios with rejected first
proposals:

- **demand_spike.** The model first proposed holding the plan, with confidence 1.0, while
  recent sales ran at about three times forecast. Policy refused a hold during a spike; the
  model then requested a planner, which is the expected outcome.
- **no_option_escalate.** It proposed a hold despite projected lost sales, then an order from
  the primary supplier labelled as an alternative. Both were refused and the exception was
  escalated after the second rejection.
- **insufficient_budget.** It proposed the right supplier but deferred too little routine
  spend to fund it, then dropped the deferral. In the three suite runs it reached the
  expected resolution after a rejected first proposal; in the further run it was escalated.
- **critical_stockout.** It chose a faster supplier where a cheaper warehouse transfer was
  available. Policy accepted this because the order is economic and goes to a planner, so the
  cost of the miss is a planner decision on a more expensive option, not an unapproved spend.

Two observations beyond pass rates. Every model error above was a proposal that the policy
check either refused or routed to a planner; none reached an order without approval. And the
model's tool use is broad rather than selective: it requests most of the available evidence
in parallel on its first turn, and its later calls differ per case (re-simulating impact,
re-checking suppliers or budget after a rejection). The confidence it states is not
calibrated: refused proposals were submitted at 0.8 to 1.0.

Caveats: one model, one prompt, nine scenarios built from synthetic data, three repeats at
temperature 0 (the repeats agreed in every scenario). The suite measures behaviour on cases
with a known answer; it does not estimate how often each case occurs in practice.

## Caveats

- Synthetic data. Demand is Poisson around a seasonal, trending mean with a fixed promo
  uplift, so it is easier to forecast than real sales, and realised fill rates near 99% say
  more about the generator than about the policy. The B2B lumpiness is the only hard case.
- History is treated as unconstrained demand. Real sales history is censored by past
  stockouts, which would bias the forecast down and the measured realised fill rate up.
- The simulation uses the production forecast setting (promo = 0). Feeding a promo plan into
  the forecast would move accuracy towards the known-promo figures, to the extent the plan is
  accurate.
- One simulation start date and one 24-week window per domain; no confidence intervals.
- Every pending PO is assumed approved and every deferred PO dropped. Planner rejections,
  supplier shortfalls and partial deliveries are not modelled.
