# Agentic supply planning

[![ci](https://github.com/kavya2693/agentic-supply-planning/actions/workflows/ci.yml/badge.svg)](https://github.com/kavya2693/agentic-supply-planning/actions/workflows/ci.yml)

A LangGraph workflow that turns a demand forecast into budgeted, approved purchase orders.
Deterministic tools do all the arithmetic. A tool-calling model investigates only the supply
exceptions, and a fixed policy recomputes every proposal it makes before anything is approved.
It ships with a retail range and a lubricants range, and the same agents run on both. All data
is synthetic, and the ERP and email integrations are simulated.

## The problem

Every two weeks, 800 SKUs (fresh produce that spoils in days to electronics with a ten-week lead
time) need a reorder decision inside a purchasing budget, and the few that will stock out
despite a normal order need someone to find an alternative. Purchasing spends money, so the
system has to be reproducible, stay inside policy, show why it ordered what it ordered, and
hand expensive or uncertain decisions to a person:

- **Deterministic tools** compute every forecast, quantity, value, budget and approval route.
- **An investigation agent** handles exceptions: stock-outs a normal order cannot prevent, late
  inbound orders, demand spikes and excess. With a model configured, the model chooses which
  read-only tools to call and proposes a resolution, and `check_policy` recomputes it and
  accepts, refuses or escalates it. Without a model, a rule-based playbook does the same job.
- **A planner** approves large orders, expedites and every supplier change, from the CLI or the
  dashboard. A paused run is checkpointed and can be resumed later in a new process.

## Dashboard

One retail cycle with `gpt-4.1-mini` as the investigator (2026-12-17). The model investigated
all nine exceptions with no fallback to rules: 29 model calls, 37,244 input and 4,663 output
tokens, $0.022.

![Dashboard for a cycle investigated by gpt-4.1-mini: the investigator column reads llm for every exception](docs/images/dashboard_model_run.png)

EXC-001 expanded: the tools the model called in order, its structured recommendation, and the
policy check that recomputed the transfer (1,377 units, cost 41.31) and auto-approved it.

![Tool calls, recommendation and policy check for one exception investigated by gpt-4.1-mini](docs/images/investigation_trace_model.png)

The same cycle with `--investigator rules`. This is the path used when no model is configured,
when a model call fails or when the run's cost limit is reached. It needs no API key.

![Dashboard for the same cycle with the rule-based investigator](docs/images/dashboard_rules.png)

![Fixed tool sequence of the rule-based playbook for one exception](docs/images/investigation_trace_rules.png)

## Architecture

The supervisor is a plain function, not a model. It reads the shared state and sends the graph
to the next agent, skipping the purchase-order agent when nothing needs ordering and the
investigation agent when no SKU is critical.

```mermaid
flowchart TD
    D["Demand agent<br/>LightGBM P50 / P90"] --> I["Inventory agent<br/>stock projection, status per SKU"]
    I -->|SKUs to order| P["Purchase-order agent<br/>order-up-to, MOQ, budget"]
    P -->|critical SKUs| X["Investigation agent<br/>one investigation per exception"]
    X --> W["Workflow agent<br/>approval routing"]
    W -->|routine, within limit| AA[Auto-approve]
    W -->|large, expedite,<br/>supplier change| H["Planner decides<br/>(graph interrupt)"]
    W -->|over budget| F[Defer]
    H -->|validated decisions,<br/>budget rechecked| W
    W --> L[("Run record: checkpoint, audit,<br/>decisions, trace, usage, outbox")]
```

One exception's investigation:

```mermaid
flowchart TD
    Q{"Model configured<br/>and within cost limit?"}
    Q -->|yes| M["Model selects tools<br/>and proposes a resolution"]
    Q -->|no, or model error| R["Rule-based playbook<br/>fixed tool sequence"]
    M --> C["check_policy<br/>recomputes every number"]
    R --> C
    C -->|refused once| M
    C --> O["auto_approved / needs_approval"]
    C -->|refused twice| E[Escalated to planner]
    M -->|confidence below 0.6,<br/>10 turns or 40,000 tokens| E
```

Agents share one typed LangGraph state, checkpointed after every step (in SQLite for CLI and
dashboard runs). [docs/USE_CASE.md](docs/USE_CASE.md) walks through the hand-offs, and the
ADRs in [docs/adr](docs/adr) record why the boundaries sit where they do.

## A sample planning cycle

Retail, `uv run supply-planning --investigator rules`, 800 seeded SKUs:

1. **Demand.** 12-week P50 and P90 forecast; holdout WAPE 8.4% against 19.6% for seasonal naive.
2. **Inventory.** 23 critical, 202 reorder, 275 healthy and 300 excess SKUs.
3. **Purchase orders.** 223 orders, critical first, using 27% of a 742,000 cycle budget.
4. **Investigation.** 9 exceptions: 3 warehouse transfers auto-approved (cost under the 500
   transfer limit), 2 excess lines held, and 2 demand spikes plus 2 stock-outs with no economic
   option escalated to the planner.
5. **Workflow.** 197 orders auto-approved and 26 sent to a planner (23 expedites, 3 large).
   ERP messages and notices go to a simulated outbox.

Each run writes `outputs/<domain>/runs/<run_id>/`: purchase orders, approval queue, inventory
health, exceptions (investigator, tool calls in order, recommendation, policy result, fallback),
audit and decision logs, node timings (`trace.jsonl`), model tokens and cost (`llm_usage.jsonl`),
outbox, a report, and a `manifest.json` with the git commit, input fingerprints, policy and KPIs.

Two exceptions from the `gpt-4.1-mini` run above, taken from its `exceptions.json`:

| | EXC-001: resolved without a planner | EXC-005: escalated after two refusals |
|---|---|---|
| Situation | RTL-0681 stocks out in week 6; supplier lead time 9 weeks | RTL-0112 stocks out in week 3; lead time 4 weeks |
| Tools the model chose | inventory, open orders, demand signals, suppliers, transfers, `simulate_stockout_impact` (twice), `simulate_budget_reallocation(amount=1000)` | inventory, open orders, demand signals, suppliers, transfers; then three simulations |
| Proposal | Transfer 1,377 units from the second warehouse, confidence 0.95 | First a hold (refused); then 96 units from `primary` as the "alternate" supplier |
| Policy check | `auto_approved`: cost 41.31, arrives week 1, under the 500 transfer limit | Refused: "primary is not an alternative supplier for RTL-0112" |
| Outcome | Transfer recorded in the decision log | Second refusal, so escalated; no order created |

In the same run both demand spikes went the same way: the model proposed a hold, the policy
refuses holds during a spike, and the model then asked for a planner itself.

## Agents and autonomy boundaries

Only the investigation agent and the wording of the briefing involve a model.

| Agent | Responsibility | Decision authority |
|---|---|---|
| Supervisor | Pick the next agent from the state | Order of agents, skips |
| Demand | 12-week P50 and P90 per SKU (LightGBM), backtest | None beyond the forecast |
| Inventory | Stock projection and status per SKU | Critical / reorder / healthy / excess |
| Purchase order | Order-up-to quantities, MOQ, what the budget funds | Quantity, priority, within-budget flag |
| Investigation | One investigation per exception, with read-only tools | Proposes only; `check_policy` decides |
| Workflow | Approval routing, resolution orders, notices, briefing | Auto-approve within limits, defer over budget, apply planner decisions |

The model may call read-only tools (inventory position, open orders, demand signals, supplier
options, transfer availability, stock-out impact, budget reallocation), submit one structured
recommendation, or ask for a planner. It may not create, approve or send an order, change a
number, spend beyond the remaining budget or skip a planner. `check_policy` recomputes quantity,
spend, units protected and budget from the tools, and:

- refuses a resolution unless the tool that establishes it was called first;
- caps transfers at available stock and projected lost sales, requires their cost to stay below
  the margin they protect, and sends them to a planner above the domain's transfer limit;
- requires alternate-supplier orders to respect MOQ and capacity, arrive before the stock-out
  and cost less in premium than the margin they protect, and always sends them to a planner;
- refuses a hold while projected sales are lost (unless demand signals show the forecast is
  overstated), and always during a demand spike;
- turns any proposal below 0.6 confidence into an escalation.

Orders from an approved resolution are created by the workflow agent, not the investigator,
and are tagged `exception_resolution`. The model-written briefing is replaced by the rule-based
one if it quotes a number that is not in the cycle's facts.

## Human approval and failure handling

| Mode | Command | Behaviour |
|---|---|---|
| Queue (default) | `supply-planning` | Items needing a planner stay `pending` in `approval_queue.csv` |
| Interactive | `supply-planning --interactive` | The graph pauses with `interrupt()` and asks in the terminal |
| Pause and resume | `supply-planning --pause`, then `--resume RUN_ID --decisions decisions.json` | The paused graph is checkpointed in SQLite; decisions come later from a file or the dashboard |

`decisions.json` maps PO and exception IDs to booleans, for example
`{"PO-0001": true, "EXC-002": false}`. An invalid payload (unknown ID, non-boolean value) is not
partly applied: the run stays paused and shows the errors. The budget is rechecked as each
decision is applied, and an approval that would exceed it is refused.

| Failure | Handling |
|---|---|
| Invalid or uneconomic proposal | Refused with reasons; the model may revise once, then the exception escalates |
| Decision without evidence | Refused; the establishing tool must be called first |
| Model numbers differ from the tools | Ignored; the policy recomputes every number |
| 10 model turns or 40,000 tokens in one investigation | Escalated to the planner |
| Run cost limit ($0.50) reached | Remaining exceptions use the playbook, recorded as `spend_limit` |
| Provider error or timeout (60 s) | Playbook for that exception, recorded as `model_error` |
| ERP or email delivery fails | Simulated transport retries; final status kept in the outbox |

## Results

Synthetic data, 800 SKUs per range, 3 years of weekly sales. These numbers show the workflow
behaving sensibly; they are not evidence of business impact.

| | Retail | Lubricants |
|---|---|---|
| Forecast WAPE, 12-week holdout | 8.4% (seasonal naive 19.6%) | 18.2% (28.2%) |
| Forecast bias / P90 coverage | −0.1% / 91% | −0.5% / 90% |
| Purchase orders | 223: 197 auto-approved, 26 to a planner | 466: 306 auto-approved, 114 to a planner, 46 deferred |
| Touchless PO rate | 88% | 66% |
| Projected fill rate: no action → approved → queue approved | 92.8% → 96.7% → 99.1% | 91.0% → 94.9% → 98.6% |
| Exceptions (rule-based) | 9: 3 transfer, 2 hold, 4 escalate | 12: 4 transfer, 4 hold, 3 escalate, 1 alternate supplier |

The holdout assumes promotions are known. Without the promo flag, which is how the production
forecast runs, rolling-origin WAPE rises from 8.4% to 11.9% in retail and from 17.8% to 20.0%
in lubricants. Fill rates are projections against the P50 forecast; replaying the policy over
24 weeks of actual sales gives 99.0% and 99.6%, which says as much about the easy synthetic
demand as about the policy. Backtests, per-family accuracy and stress tests (budget cuts, a
supplier delay, a demand spike) are in [docs/EVALUATION.md](docs/EVALUATION.md).

**Investigation agent.** `supply-planning-agent-eval` runs nine scenarios built from a real
cycle, each altered so the right resolution is known (critical stock-out, tight budget, supplier
delay, alternate supplier, transfer, conflicting signals, excess, demand spike, no viable
option). A run passes only if it picks the right resolution, calls the establishing tools
before deciding, gets its first proposal past the policy, and finishes within limits.

| Investigator | Result | What it shows |
|---|---|---|
| Rule-based playbook (in CI) | 9 / 9 scenarios | The scenarios and the policy agree |
| `gpt-4.1-mini`, temperature 0, 3 runs each (run once locally, not in CI) | 15 / 27 runs | Right resolution in 88.9%, first proposal passed policy in 66.7%, $0.082 in total |

The model fails in two consistent ways: it prefers a faster supplier over a cheaper transfer,
and it proposes holds the policy refuses. In the live runs no model mistake reached an order
without a policy refusal or a planner. Per-scenario results are in
[docs/EVALUATION.md](docs/EVALUATION.md#investigation-agent). The investigation-loop tests use
a scripted stand-in model (`tests/conftest.py`), so they test dispatch, limits, fallback and
escalation, not model quality.

## Install, run and test

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). No API key is needed.

```bash
uv sync --locked --all-groups
export LLM_PROVIDER=none                                # never call a model

uv run supply-planning --refresh                        # retail: generate data, train, run a cycle
uv run supply-planning --domain lubricants --refresh    # same agents, lubricants range
uv run supply-planning-agent-eval                       # rule-based scenario suite (9 / 9)
uv run supply-planning-eval --domain all                # rolling backtest, stress tests, replay

make check                                              # ruff, ruff format, mypy, pytest
make dashboard                                          # Streamlit on http://localhost:8501

docker build -t supply-planning . && docker run --rm supply-planning
```

The dashboard starts new cycles with the model off and shows the approval form for paused runs.
To use a model, copy `.env.example` to `.env` (gitignored), set `OPENAI_API_KEY` and leave
`LLM_PROVIDER` unset; OpenRouter and a local Ollama server are the fallbacks, and the model,
limits and prices are set in the same file. Planning policy (budgets, approval and transfer
limits, cover targets, investigation limits) is in `src/supply_planning/config.py`.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs with `LLM_PROVIDER=none` and
no credentials: lint, format, types, tests, a cycle for each domain, the scenario suite, and a
Docker build that runs one cycle in the image.

## Limitations and trade-offs

- **Synthetic data.** Demand is Poisson around a seasonal mean; real sales are harder to
  forecast and are censored by past stock-outs.
- **Simulated integrations.** The ERP and email transports only record messages.
- **One model on nine scenarios.** `gpt-4.1-mini` passes 15 of 27 runs, and its stated
  confidence is not calibrated. Only the last policy reason is stored per exception.
- **Simplified network.** One stocking point per range plus one transfer warehouse, one open
  order per SKU in the stock projection, perishables modelled by a cover limit rather than
  batch expiry, and no supplier price breaks.
- **Local only.** SQLite checkpoints mean one machine and one writer; the dashboard has no
  authentication.

| Choice | Gained | Given up |
|---|---|---|
| Supervisor routing in code | Reproducible agent order, no model cost to route | Cannot adapt the order for an unusual cycle |
| Model limited to exceptions | Forecasts, quantities and budgets are never model output | The model cannot improve the routine plan |
| Policy recomputes every proposal | A model arithmetic error cannot reach an order | Each new action needs a policy rule first |
| Supplier changes always go to a planner | No unapproved spend on a new supplier | Lower touchless rate |

## License

MIT
