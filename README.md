# Agentic supply planning: multi-agent forecasting, inventory and procurement orchestration

A LangGraph supervisor and five agents turn a demand forecast into budgeted, approved
purchase orders, investigate supply exceptions with tool-calling, and stop for a planner
where money or risk calls for one. Ships with a retail range (groceries to electronics) and
a lubricants range; the agents run unchanged on both. All data is synthetic and all
external integrations are simulated.

## 1. Problem and summary

A retailer carrying hundreds of SKUs, from fresh produce that spoils in days to imported
electronics accessories with a ten-week lead time, has to decide every two weeks, SKU by
SKU, what to reorder, what to expedite and what is already overstocked, within a purchasing
budget and ahead of seasonal peaks. A forecast alone does not settle this: it still has to
become hundreds of order decisions, approvals and messages per cycle, and the SKUs that will
stock out despite a normal order need someone to work out an alternative.

Purchasing is money leaving the business, so the system has to be reproducible, stay inside
budget and policy, show why it ordered what it ordered, and hand expensive or uncertain
decisions to a person. The design splits the work accordingly:

- **Deterministic tools** compute every forecast, quantity, value, budget and approval route.
- **An investigation agent** handles exceptions (stock-outs a normal order cannot prevent,
  late inbound orders, demand spikes, excess). With a model configured it chooses which
  tools to call, compares options and proposes a resolution; a deterministic policy check
  recomputes and accepts, rejects or escalates the proposal. Without a model, a rule-based
  playbook does the same job.
- **A planner** approves large orders, expedites and every supplier change, through the CLI
  or the dashboard; a paused run is persisted and can be resumed later.

## 2. Dashboard

### Model-driven investigation (gpt-4.1-mini)

One retail cycle run on 2026-12-17 with `gpt-4.1-mini` as the investigator
(`uv run supply-planning`, with `OPENAI_API_KEY` set). All nine exceptions were investigated
by the model, with no fallback to rules: 29 model calls, 37,244 input and 4,663 output
tokens, $0.022.

![Dashboard for a cycle investigated by gpt-4.1-mini: the investigator column reads llm for every exception](docs/images/dashboard_model_run.png)

EXC-001 expanded: the tools the model chose to call, in order, including two follow-up
simulations with arguments it picked; its structured recommendation with evidence and the
alternatives it rejected; and the policy check, which recomputed the transfer (1,377 units,
cost 41.31) and auto-approved it because the cost is under the retail transfer limit.

![Tool calls, recommendation and policy check for one exception investigated by gpt-4.1-mini](docs/images/investigation_trace_model.png)

The same run also shows the model's known weakness (see
[the evaluation](docs/EVALUATION.md#investigation-agent)): for EXC-002 it ordered 120 units
from a faster supplier at a premium of 348 where a warehouse transfer was cheaper. The policy
accepted the order as economic but routed it to a planner (`needs_approval`), so it is not
placed without a person.

### Rule-based fallback

The same cycle with `--investigator rules`, the path used when no model is configured, when a
model fails, or when its limits are reached. The playbook calls a fixed sequence of tools and
needs no API key; the investigator column reads `rules`.

![Dashboard for the same cycle with the rule-based investigator](docs/images/dashboard_rules.png)

![Fixed tool sequence of the rule-based playbook for one exception](docs/images/investigation_trace_rules.png)

### Running it

```bash
uv sync --all-groups
uv run supply-planning --investigator rules       # create a run without model calls
make dashboard                                    # http://localhost:8501
```

The sidebar starts a new cycle (the model investigator is off by default, so opening the
dashboard never calls a paid API) and, for a paused run, shows an approval form that
resumes the persisted graph.

## 3. Architecture

```mermaid
flowchart TD
    S[Supervisor] --> D[Demand agent<br/>LightGBM P50 / P90]
    D --> S
    S --> I[Inventory agent<br/>stock projection, status per SKU]
    I --> S
    S --> P[Purchase-order agent<br/>order-up-to, MOQ, budget]
    P --> S
    S -->|critical SKUs present| X[Investigation agent]
    X --> S
    S --> W[Workflow agent<br/>routing, approvals, notices]

    subgraph investigation [Per exception]
        X1{Model configured<br/>and within limits?}
        X1 -->|yes| M[Model selects tools<br/>and proposes a resolution]
        X1 -->|no, or model error| R[Rule-based playbook]
        M --> C[Policy check<br/>recomputes all numbers]
        R --> C
        C -->|rejected: revise once,<br/>a second rejection escalates| M
        C --> O[auto_approved / needs_approval / escalated]
    end
    X -.-> X1

    W --> A{Approval policy}
    A -->|routine, within limit| AA[Auto-approve]
    A -->|large, expedite, supplier change| H[interrupt: planner decides]
    A -->|over budget| F[Defer]
    H -->|validated decisions,<br/>budget rechecked| W
    W --> B[Briefing<br/>model or rules, numbers grounded]
    W --> E[Simulated ERP / email outbox]
    W --> L[(Run record: SQLite checkpoint,<br/>audit, decisions, trace, usage)]
```

Agents communicate through one typed LangGraph state, checkpointed after every step
(in SQLite for CLI and dashboard runs). The supervisor routes on that state: it skips the
purchase-order agent when nothing needs ordering and the investigation agent when no SKU is
critical. [docs/USE_CASE.md](docs/USE_CASE.md) walks through the hand-offs, and the two
ADRs in [docs/adr](docs/adr) record why the boundaries sit where they do.

## 4. A sample planning cycle

Retail, `uv run supply-planning --investigator rules` (seeded data, 800 SKUs):

1. **Demand.** 12-week P50 and P90 forecast; holdout WAPE 8.4% against 19.6% for seasonal naive.
2. **Inventory.** 23 critical, 202 reorder, 275 healthy, 300 excess SKUs.
3. **Purchase orders.** 223 orders, critical first, within a cycle budget of 742,000 (27% used).
4. **Investigation.** 9 exceptions: 3 resolved by a warehouse transfer that the policy
   auto-approved (cost below the 500 transfer limit), 2 excess lines held, 2 demand spikes
   and 2 stock-outs with no economic option escalated to the planner.
5. **Workflow.** 197 orders auto-approved, 26 routed to a planner (23 expedites, 3 large).
   Notices go to procurement, planner, finance and sales; ERP messages are written to a
   simulated outbox.

Every run writes a versioned record to `outputs/<domain>/runs/<run_id>/`: the purchase
orders, approval queue, inventory health, exceptions with their tool calls, audit log,
per-item decision log, node trace, model usage, outbox, report, and a `manifest.json` with
the git commit, input data fingerprints, policy settings and KPIs.

## 5. Agents and autonomy boundaries

| Agent | Decides | Model involvement |
|---|---|---|
| Supervisor | Which agent runs next | None |
| Demand | P50 / P90 demand per SKU per week | None (LightGBM) |
| Inventory | Critical / reorder / healthy / excess per SKU | None |
| Purchase order | What to order, how much, what the budget funds | None |
| Investigation | How to resolve each exception: transfer, alternate supplier, hold or escalate | Model chooses tools and proposes; policy decides. Rules when no model |
| Workflow | Approval route, deferrals, notices | None; the briefing text may be model-written |

What the model may do: call read-only tools (inventory position, open orders, demand
signals, supplier options, transfer availability, stock-out impact, budget reallocation),
propose one structured recommendation, or ask for a planner.

What it may not do: create, approve or send an order; change a number; spend beyond the
remaining budget; skip a planner. Every proposal passes through `check_policy`, which
recomputes quantity, spend, units protected and budget from the tools and applies these rules:

- a resolution must cite the tool that establishes it (transfer availability, supplier
  options, demand signals, budget reallocation) or it is refused;
- transfers are capped at available stock and projected lost sales; their cost must not
  exceed the margin they protect; above the domain's transfer limit they need approval;
- alternate-supplier orders must respect MOQ and capacity, arrive before the stock-out,
  cost less in premium than the margin they protect, and always need approval; routine
  orders may be deferred to fund them, critical ones may not;
- holding the plan is refused while projected sales are being lost, unless demand signals
  show the forecast is overstated, and always refused during a demand spike;
- confidence below 0.6 turns any proposal into an escalation.

Orders that come out of an approved resolution are created by the workflow agent, not the
investigator, and are tagged `exception_resolution` in the PO table and decision log.

## 6. Results

Synthetic data, 800 SKUs per range, 3 years weekly. These numbers show the workflow
behaving sensibly; they are not evidence of business impact.

| | Retail | Lubricants |
|---|---|---|
| Forecast WAPE, 12-week holdout | 8.4% (seasonal naive 19.6%, 4-week average 18.4%) | 18.2% (28.2%, 27.4%) |
| Forecast bias / P90 coverage | −0.1% / 91% | −0.5% / 90% |
| Stock status | 23 critical · 202 reorder · 275 healthy · 300 excess | 93 critical · 376 reorder · 203 healthy · 128 excess |
| Purchase orders | 223: 197 auto-approved, 26 to a planner | 466: 306 auto-approved, 114 to a planner, 46 deferred by budget |
| Touchless PO rate | 88% | 66% |
| Projected fill rate over the protection window | 92.8% no action → 96.7% approved → 99.1% queue approved | 91.0% → 94.9% → 98.6% |
| Exceptions investigated (rule-based) | 9: 3 transfer, 2 hold, 4 escalate | 12: 4 transfer, 4 hold, 3 escalate, 1 alternate supplier |
| DIO / excess stock value | 49.8 days / 411,788 | 62.0 days / 1,608,509 |

Fill rates in the cycle are **projections** against the P50 forecast, not achieved service.
Replaying the policy over 24 weeks of actual sales gives a realised fill rate of 99.0% in
retail and 99.6% in lubricants against mean projections of 97.1% and 96.4%: the projection
is conservative and ranks risk, but its level should not be quoted as expected service, and
the realised figure says as much about the easy synthetic demand as about the policy.

The holdout WAPE assumes promotions are known. Without the promo flag, which is how the
production forecast runs, rolling-origin WAPE rises from 8.4% to 11.9% in retail and from
17.8% to 20.0% in lubricants. Details, per-family accuracy and stress tests are in
[docs/EVALUATION.md](docs/EVALUATION.md).

## 7. Human approval

Three ways to handle the items that need a planner:

| Mode | Command | Behaviour |
|---|---|---|
| Queue (default) | `supply-planning` | The graph does not stop. Large orders, expedites and resolutions that need approval stay `pending` in `approval_queue.csv` and the decision log. |
| Interactive | `supply-planning --interactive` | The graph pauses with `interrupt()` and asks for each pending item in the terminal, then resumes. |
| Pause and resume | `supply-planning --pause`, then `supply-planning --resume RUN_ID --decisions decisions.json` | The paused graph is checkpointed in SQLite and the process exits. Decisions are supplied later from a file, or from the dashboard form. |

`decisions.json` maps IDs to booleans, for example `{"PO-0001": true, "EXC-002": false}`: PO
IDs come from the run's `approval_queue.csv`, exception IDs from `exceptions.json`. The
workflow agent validates the payload before applying it: IDs must belong to the pending
queue, values must be booleans. An invalid payload is not partly applied: the run stays
paused, the errors are shown, and the planner is asked again until a valid payload arrives.
Items left unanswered stay `pending`. As decisions are applied the budget is checked again,
and an approval that would exceed it is refused. Every PO and exception gets its own
decision record with who decided, when, its value and route.

## 8. Governance and failure handling

| Failure | Handling |
|---|---|
| Model proposes an invalid or uneconomic resolution | Policy rejects it with reasons and the model may revise; a second rejection escalates the exception |
| Model decides without evidence | Refused; it must call the tool that establishes the action |
| Model returns numbers that differ from the tools | Ignored; the policy check recomputes every quantity and value |
| Model loops | Bounded at 10 steps per exception, then escalated |
| Token or cost budget exhausted | 40,000 tokens per investigation, $0.50 per run (configurable); the rule-based playbook takes over and the fallback is recorded |
| Provider error or timeout | Rule-based playbook for that exception, recorded as `model_error` |
| Low confidence | Below 0.6 the proposal becomes an escalation |
| Briefing quotes a number not in the cycle's facts | Model briefing discarded for the rule-based one |
| Malformed approval payload | Nothing applied; the run stays paused and the planner sees the errors until a valid payload arrives |
| Approvals would exceed the cycle budget | Rechecked item by item as decisions are applied; an approval that would exceed it is refused and logged as `over budget` |
| ERP or email delivery fails | Simulated transport retries; final failures are recorded in the outbox with their status |
| Planner not available when the run pauses | The paused graph is checkpointed in SQLite and resumed later, in a new process, with `--resume` or from the dashboard |

Every investigation records its investigator (`llm` or `rules`), the tool calls in order,
the recommendation, the policy result and any fallback reason. Model calls record tokens,
latency and cost in `llm_usage.jsonl`; graph nodes record durations in `trace.jsonl`.

## 9. Evaluation

**Forecast and policy.** `uv run supply-planning-eval --domain all` runs a six-origin
rolling backtest with and without known promotions, accuracy per product family, stress
tests (budget ×0.75 / ×0.5 / ×0.25, a two-week supplier delay, a 30% demand spike), and a
24-week replay of the policy against actual sales. Results and caveats:
[docs/EVALUATION.md](docs/EVALUATION.md).

**Investigation agent.** `uv run supply-planning-agent-eval` runs nine scenarios built from a
real cycle, each altered so the right resolution is known: critical stock-out, insufficient
budget, supplier delay, alternative-supplier selection, inter-warehouse transfer,
conflicting signals, excess inventory, demand spike, and a case with no viable option. Each
run is scored on the resolution chosen, whether the establishing tools were called before
deciding, whether the first proposal passed policy, and whether it finished within limits;
model runs also report latency, tokens, cost and fallback rate.

| Investigator | Scenarios passed | Notes |
|---|---|---|
| Rule-based playbook | 9 / 9 | Deterministic; checks the scenarios and the policy, not a model |
| `gpt-4.1-mini`, 3 runs per scenario | 15 / 27 | Right resolution in 88.9% of runs; first proposal passed policy in 66.7%; no model error reached an order without a policy refusal or a planner; $0.082 for all 27 runs |

**Tests.** `make check` runs ruff, mypy and pytest. The investigation-loop tests use a
scripted stand-in model that replays fixed tool calls; they test the loop's mechanics
(dispatch, policy feedback, limits, fallback, escalation), not model quality. No test
calls a real provider, and CI runs without credentials.

## 10. Install and deploy

```bash
uv sync --all-groups
uv run supply-planning --refresh                       # retail: generate data, train, run a cycle
uv run supply-planning --domain lubricants --refresh   # same agents, lubricants range
uv run supply-planning --investigator rules            # never call a model
make check                                             # ruff, format, mypy, pytest
make dashboard
docker build -t supply-planning . && docker run --rm supply-planning
```

Model configuration, copied from `.env.example` into `.env` (never committed):

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | | OpenAI, used first when set |
| `OPENROUTER_API_KEY` | | OpenRouter, used when no OpenAI key is set |
| `LLM_PROVIDER` | auto | Force `openai`, `openrouter`, `ollama` or `none` |
| `LLM_MODEL` | `gpt-4.1-mini` (OpenAI), `openai/gpt-4o-mini` (OpenRouter), `llama3.2` (Ollama) | Model name |
| `LLM_MAX_TOKENS_PER_INVESTIGATION` | 40000 | Per-exception token limit |
| `LLM_MAX_COST_PER_RUN_USD` | 0.50 | Per-run cost limit |
| `LLM_TIMEOUT_S` | 60 | Per-call timeout |
| `LLM_PRICE_INPUT_PER_M`, `LLM_PRICE_OUTPUT_PER_M` | built in for the two default hosted models | Prices for cost tracking and the cost limit; a model with no known price counts as free, so only the token limit applies |

With no provider, the workflow uses the rule-based investigator and briefing; nothing that
decides an order changes. Policy (budgets, approval and transfer limits, review period,
cover targets, investigation limits) lives in `src/supply_planning/config.py`.

The Docker image runs one cycle with the rule-based investigator. CI lints, type-checks,
tests, runs both domains end to end and the rule-based scenario suite, and builds and runs
the image.

```
src/supply_planning/
  domains.py        retail and lubricants profiles
  data.py           seeded synthetic generator (SKUs, weekly sales, stock, open orders)
  network.py        synthetic alternative suppliers and second-warehouse stock
  forecast.py       global LightGBM, 12-week horizon, P50 and P90, backtest
  tools.py          stock projection, order-up-to, budget, routing, KPIs
  exceptions.py     exception detection, investigation tools, policy check
  investigator.py   model tool-calling loop and rule-based playbook
  graph.py          LangGraph supervisor and agents, approval validation
  service.py        SQLite-checkpointed runs, run records, report
  integrations.py   simulated ERP and email transport with retries
  llm.py            provider selection, usage and cost tracking, spend limits
  evaluation.py     rolling backtest, stress tests, policy replay
  agent_eval.py     investigation scenario suite
  cli.py            command line
dashboard/app.py    Streamlit dashboard
```

## 11. Limitations and roadmap

- **Synthetic data only.** Demand is Poisson around a seasonal mean; real sales are harder to
  forecast and are censored by past stock-outs.
- **Simulated integrations.** The ERP and email transports only record messages; there is
  no real ERP, supplier portal or mail server.
- **Model investigator evaluated on one model and nine scenarios.** `gpt-4.1-mini` misses two
  cases consistently (it prefers a supplier over a cheaper transfer, and proposes holds the
  policy refuses); its stated confidence is not calibrated. See the evaluation.
- **Single echelon plus one transfer source.** One stocking point per range and one second
  warehouse; no store-level allocation.
- **One open order per SKU** in the stock projection, which makes the projected fill rate
  conservative (see the evaluation).
- **Perishables** are modelled by a short cover limit, not batch expiry.
- **No supplier price breaks**; alternative suppliers carry a flat premium and capacity.

Next steps: compare models and prompts on the scenario suite and add harder scenarios; feed a promo
plan into the production forecast; model multiple open orders per SKU; add partial
deliveries and planner rejections to the policy replay.

## License

MIT
