# ADR-0002: A model may investigate exceptions; policy decides

## Status
Accepted

## Context
The regular cycle handles SKUs whose normal order arrives in time. The rest need judgement:
a critical SKU that will stock out before its order lands, an inbound order that is late, a
demand spike, heavy excess. The options (a transfer from the second warehouse, a faster
supplier at a premium, deferring routine orders to fund it, holding, escalating) depend on
which evidence matters for that case, and the useful sequence of checks differs between
cases. A fixed playbook covers the common paths but checks the same things every time.

ADR-0001 keeps money decisions deterministic. This decision has to keep that property while
letting a model choose what to investigate.

## Decision
- An investigation agent runs after the purchase-order agent when any SKU is critical. Each
  exception is investigated separately.
- With a model configured, the model receives read-only tools (inventory position, open
  orders, demand signals, supplier options, transfer availability, stock-out impact, budget
  reallocation) and chooses which to call. It ends by submitting one structured
  recommendation (action, quantity, supplier, routine orders to defer, evidence,
  alternatives considered, confidence) or by requesting a planner.
- `check_policy` recomputes every number from the tools and returns `auto_approved`,
  `needs_approval`, `escalated` or `rejected` with reasons. The model's own figures are never
  used. Rejections go back to the model once; a second rejection escalates.
- An action is refused unless the tool that establishes it was called first.
- Only small transfers (below `TRANSFER_AUTO_LIMIT`) and holds with no projected lost sales
  are auto-approved. Every supplier change needs a planner. Critical orders are never
  deferred to fund a resolution.
- The resulting order is created by the workflow agent after approval, not by the
  investigator.
- Limits: 10 model turns per exception, a token limit per investigation, a cost limit per run,
  escalation below 0.6 confidence. Reaching the turn or token limit escalates the exception
  to the planner. When the run's cost limit is reached or the provider fails, the rule-based
  playbook handles the exception and the fallback is recorded.

## Alternatives rejected
- **Let the model write orders directly.** Fails reproducibility and audit; a hallucinated
  quantity would spend money.
- **Model output as advice only, all decisions by a planner.** Safe but sends every exception
  to a person, including the transfers a policy can approve on its own.
- **Rules only.** Kept as the fallback and the CI path; it cannot weigh evidence it was not
  written to check.

## Consequences
- Exception handling works without a model, and model runs can be compared with the playbook
  on the same scenario suite (`supply-planning-agent-eval`).
- Policy changes live in `exceptions.check_policy`, separate from the model prompt; the
  prompt describes the policy but does not enforce it.
- Model runs cost money and are not reproducible token for token; the resulting orders are,
  because policy recomputes them.
