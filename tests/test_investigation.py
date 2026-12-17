"""Investigation loop and policy tests. The model-loop tests use ScriptedModel, a replayed
response list: they check the loop's mechanics (tool dispatch, policy feedback, limits,
fallback), not the quality of any real model's decisions."""

import math

import pytest
from conftest import ScriptedModel, say, tool_call

from supply_planning import agent_eval as ae
from supply_planning import exceptions as ex
from supply_planning.investigator import investigate, investigate_with_llm, investigate_with_rules
from supply_planning.llm import SpendLimit


def _scenario(name):
    sc = next(s for s in ae.SCENARIOS if s.name == name)
    ctx = ae.build_context(sc.domain, sc.budget_factor, sc.adjust)
    exc = ae.pick_exception(ctx, sc)
    sc.prepare(ctx, exc)
    return ctx, exc


def _last_tool_result(messages):
    import json

    return json.loads(messages[-1].content)


def test_rule_investigator_passes_every_scenario():
    rows = ae.run_suite(investigate_with_rules)
    assert [r["scenario"] for r in rows if not r["passed"]] == []


def test_model_loop_dispatches_tools_and_uses_their_results():
    ctx, exc = _scenario("inter_warehouse_transfer")
    sku = exc["sku"]

    def submit(messages):
        units = int(_last_tool_result(messages)["available_units"])
        args = {"action": "transfer", "quantity": units, "confidence": 0.9, "evidence": ["free stock"]}
        return say(tool_call("submit_recommendation", args))

    model = ScriptedModel([say(tool_call("check_transfer_availability", {"sku": sku})), submit])
    r = investigate_with_llm(model, exc, ctx)
    assert r["investigator"] == "llm"
    assert [c["tool"] for c in r["tool_calls"]] == ["check_transfer_availability", "submit_recommendation"]
    assert r["recommendation"]["action"] == "transfer"
    assert r["policy"]["outcome"] in ("auto_approved", "needs_approval")
    assert len(r["llm_usage"]) == 2 and r["llm_usage"][0]["input_tokens"] == 1000
    assert "submit_recommendation" in model.tool_names


def test_policy_rejection_is_returned_and_a_revision_accepted():
    ctx, exc = _scenario("alternative_supplier_selection")
    sku = exc["sku"]
    alt = ctx.suppliers[ctx.suppliers.sku == sku].sort_values("lead_time_weeks").iloc[0]
    good_qty = int(math.ceil(exc["lost_units_current_plan"] / alt.moq) * alt.moq)
    model = ScriptedModel(
        [
            say(tool_call("get_supplier_options", {"sku": sku})),
            say(
                tool_call(
                    "submit_recommendation",
                    {
                        "action": "alternate_supplier",
                        "supplier": alt.supplier,
                        "quantity": good_qty * 50,
                        "confidence": 0.9,
                    },
                )
            ),
            say(
                tool_call(
                    "submit_recommendation",
                    {
                        "action": "alternate_supplier",
                        "supplier": alt.supplier,
                        "quantity": good_qty,
                        "confidence": 0.9,
                    },
                )
            ),
        ]
    )
    r = investigate_with_llm(model, exc, ctx)
    feedback = _last_tool_result(model.histories[2])
    assert feedback["accepted"] is False and any("exceeds" in x for x in feedback["reasons"])
    assert r["policy_rejections"] == 1
    assert r["policy"]["outcome"] == "needs_approval" and r["policy"]["quantity"] == good_qty
    assert r["policy"]["spend"] == pytest.approx(good_qty * alt.unit_cost, abs=0.01)


def test_proposal_without_evidence_is_refused():
    ctx, exc = _scenario("inter_warehouse_transfer")
    model = ScriptedModel(
        [say(tool_call("submit_recommendation", {"action": "transfer", "quantity": 1, "confidence": 0.9}))]
        * 2
    )
    r = investigate_with_llm(model, exc, ctx)
    assert r["recommendation"]["action"] == "escalate"
    assert "check_transfer_availability" in r["recommendation"]["rationale"]


def test_unknown_supplier_twice_escalates():
    ctx, exc = _scenario("critical_stockout")
    bad = {"action": "alternate_supplier", "supplier": "ACME", "quantity": 10, "confidence": 0.9}
    model = ScriptedModel(
        [
            say(tool_call("get_supplier_options", {"sku": exc["sku"]})),
            say(tool_call("submit_recommendation", bad)),
            say(tool_call("submit_recommendation", bad)),
        ]
    )
    r = investigate_with_llm(model, exc, ctx)
    assert r["policy_rejections"] == 2
    assert r["decision"] == "escalated" and "ACME" in r["recommendation"]["rationale"]


def test_low_confidence_escalates_with_the_evidence():
    ctx, exc = _scenario("inter_warehouse_transfer")
    model = ScriptedModel(
        [
            say(tool_call("check_transfer_availability", {"sku": exc["sku"]})),
            say(
                tool_call(
                    "submit_recommendation",
                    {"action": "transfer", "quantity": 1, "confidence": 0.3, "evidence": ["partial data"]},
                )
            ),
        ]
    )
    r = investigate_with_llm(model, exc, ctx)
    assert r["decision"] == "escalated"
    assert r["recommendation"]["confidence"] == 0.3 and r["recommendation"]["evidence"] == ["partial data"]


def test_step_limit_escalates():
    ctx, exc = _scenario("critical_stockout")
    model = ScriptedModel([say(tool_call("get_inventory_position", {"sku": exc["sku"]}))] * 4)
    r = investigate_with_llm(model, exc, ctx, max_steps=4)
    assert r["decision"] == "escalated" and "4 model turns" in r["recommendation"]["rationale"]


def test_token_limit_escalates():
    ctx, exc = _scenario("critical_stockout")
    model = ScriptedModel([say(tool_call("get_inventory_position", {"sku": exc["sku"]}))] * 5)
    r = investigate_with_llm(model, exc, ctx, SpendLimit(max_tokens_per_investigation=1500))
    assert r["decision"] == "escalated" and "token limit" in r["recommendation"]["rationale"]
    assert len(r["llm_usage"]) == 2


def test_model_failure_falls_back_to_rules():
    class Broken(ScriptedModel):
        def invoke(self, messages):
            raise TimeoutError

    ctx, exc = _scenario("inter_warehouse_transfer")
    r = investigate(exc, ctx, Broken([]))
    assert r["investigator"] == "rules" and r["fallback"] == "model_error"
    assert r["recommendation"]["action"] == "transfer"


def test_run_spend_limit_falls_back_to_rules():
    ctx, exc = _scenario("inter_warehouse_transfer")
    limit = SpendLimit(max_cost_per_run_usd=0.01, spent_usd=0.02)
    r = investigate(exc, ctx, ScriptedModel([]), limit)
    assert r["investigator"] == "rules" and r["fallback"] == "spend_limit"


def test_policy_recomputes_and_bounds_every_number():
    ctx, exc = _scenario("inter_warehouse_transfer")
    free = int(ex.check_transfer_availability(ctx, exc["sku"])["available_units"])
    too_many = ex.Recommendation(exception_id=exc["exception_id"], action="transfer", quantity=free + 10_000)
    assert ex.check_policy(too_many, exc, ctx).outcome == "rejected"
    ok = ex.Recommendation(exception_id=exc["exception_id"], action="transfer", quantity=free)
    result = ex.check_policy(ok, exc, ctx)
    cpu = float(ctx.dc2.loc[exc["sku"], "cost_per_unit"])
    assert result.outcome != "rejected" and result.cost == pytest.approx(free * cpu, abs=0.01)
    wrong_id = ex.Recommendation(exception_id="EXC-999", action="transfer", quantity=free)
    assert ex.check_policy(wrong_id, exc, ctx).outcome == "rejected"


def test_deferring_a_critical_order_is_refused():
    ctx, exc = _scenario("insufficient_budget")
    critical_po = ctx.pos[(ctx.pos.status == "critical") & (ctx.pos.sku != exc["sku"])].po_id.iloc[0]
    alt = ctx.suppliers[ctx.suppliers.sku == exc["sku"]].iloc[0]
    rec = ex.Recommendation(
        exception_id=exc["exception_id"],
        action="alternate_supplier",
        supplier=alt.supplier,
        quantity=int(alt.moq),
        defer_po_ids=[critical_po],
    )
    result = ex.check_policy(rec, exc, ctx)
    assert result.outcome == "rejected"
    assert any("not a funded routine order" in r for r in result.reasons)


def test_hold_is_refused_while_projected_sales_are_lost():
    ctx, exc = _scenario("critical_stockout")
    rec = ex.Recommendation(exception_id=exc["exception_id"], action="hold")
    assert ex.check_policy(rec, exc, ctx).outcome == "rejected"


def test_hold_through_a_demand_spike_is_refused():
    ctx, exc = _scenario("demand_spike")
    rec = ex.Recommendation(exception_id=exc["exception_id"], action="hold")
    result = ex.check_policy(rec, exc, ctx)
    assert result.outcome == "rejected" and "spike" in result.reasons[0]


def _supplier_rec(ctx, exc, defer):
    alt = ctx.suppliers[ctx.suppliers.sku == exc["sku"]].iloc[0]
    return ex.Recommendation(
        exception_id=exc["exception_id"],
        action="alternate_supplier",
        supplier=alt.supplier,
        quantity=int(alt.moq),
        defer_po_ids=defer,
    )


def test_repeating_a_deferred_order_does_not_free_more_budget():
    ctx, exc = _scenario("insufficient_budget")
    routine = ctx.pos[(ctx.pos.status == "reorder") & ctx.pos.within_budget & (ctx.pos.sku != exc["sku"])]
    po_id = routine.po_id.iloc[0]
    result = ex.check_policy(_supplier_rec(ctx, exc, [po_id] * 3), exc, ctx)
    assert result.outcome == "rejected"
    assert any("more than once" in r for r in result.reasons)


def test_only_a_supplier_order_may_defer_routine_orders():
    ctx, exc = _scenario("inter_warehouse_transfer")
    routine = ctx.pos[(ctx.pos.status == "reorder") & ctx.pos.within_budget & (ctx.pos.sku != exc["sku"])]
    free = int(ex.check_transfer_availability(ctx, exc["sku"])["available_units"])
    rec = ex.Recommendation(
        exception_id=exc["exception_id"],
        action="transfer",
        quantity=free,
        defer_po_ids=[routine.po_id.iloc[0]],
    )
    result = ex.check_policy(rec, exc, ctx)
    assert result.outcome == "rejected" and "alternate-supplier" in result.reasons[0]


def test_unstated_confidence_escalates():
    ctx, exc = _scenario("inter_warehouse_transfer")
    sku = exc["sku"]
    model = ScriptedModel(
        [
            say(tool_call("check_transfer_availability", {"sku": sku})),
            say(tool_call("submit_recommendation", {"action": "transfer", "quantity": 1})),
        ]
    )
    r = investigate_with_llm(model, exc, ctx)
    assert r["decision"] == "escalated" and "not stated" in r["recommendation"]["rationale"]


def test_evidence_for_another_sku_does_not_count():
    ctx, exc = _scenario("inter_warehouse_transfer")
    other = next(s for s in ctx.dc2.index if s != exc["sku"])
    submit = say(tool_call("submit_recommendation", {"action": "transfer", "quantity": 1, "confidence": 0.9}))
    model = ScriptedModel([say(tool_call("check_transfer_availability", {"sku": other})), submit, submit])
    r = investigate_with_llm(model, exc, ctx)
    assert r["recommendation"]["action"] == "escalate"
    assert "check_transfer_availability" in r["recommendation"]["rationale"]


def test_defects_in_the_loop_are_not_hidden_by_the_fallback():
    class Defective(ScriptedModel):
        def invoke(self, messages):
            raise KeyError("missing field")

    ctx, exc = _scenario("inter_warehouse_transfer")
    with pytest.raises(KeyError):
        investigate(exc, ctx, Defective([]))
