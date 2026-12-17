import json
import uuid

import pandas as pd
from langgraph.types import Command

from supply_planning import service
from supply_planning.graph import build_graph, ungrounded_numbers, validate_decisions
from supply_planning.integrations import MockTransport, build_outbox


def _paused(domain):
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    s = g.invoke({"domain": domain, "interactive": True, "investigator": "rules"}, cfg)
    return g, cfg, s, s["__interrupt__"][0].value


def test_validate_decisions():
    assert validate_decisions({"PO-1": True}, {"PO-1"}) == ({"PO-1": True}, [])
    clean, errors = validate_decisions({"PO-1": "yes", "PO-9": True}, {"PO-1"})
    assert clean == {} and len(errors) == 2
    assert validate_decisions(["PO-1"], {"PO-1"})[1]


def test_budget_deferred_order_cannot_be_approved_through_resume():
    g, cfg, s, _payload = _paused("lubricants")
    deferred = next(p["po_id"] for p in s["pos"] if not p["within_budget"])
    s = g.invoke(Command(resume={deferred: True}), cfg)
    retry = s["__interrupt__"][0].value
    assert any(deferred in e for e in retry["errors"])
    pending_ids = [p["po_id"] for p in retry["pending"]]
    s = g.invoke(Command(resume={pending_ids[0]: True}), cfg)
    final = pd.DataFrame(s["pos"]).set_index("po_id")
    assert final.loc[deferred, "decision"] == "deferred"
    assert final.loc[pending_ids[0], "decision"] == "approved"


def test_unanswered_items_stay_pending_with_history():
    g, cfg, _, payload = _paused("retail")
    first = payload["pending"][0]["po_id"]
    s = g.invoke(Command(resume={first: False}), cfg)
    log = {d["id"]: d for d in s["decisions"]}
    assert log[first]["decision"] == "rejected" and log[first]["decided_by"] == "planner"
    others = [p["po_id"] for p in payload["pending"][1:]]
    assert all(log[o]["decision"] == "pending" for o in others)
    auto = [d for d in s["decisions"] if d["decided_by"] == "policy" and d["decision"] == "approved"]
    assert auto, "auto-approved orders are recorded individually"


def test_approved_supplier_resolution_creates_order_and_defers_routine_ones():
    g, cfg, s, payload = _paused("lubricants")
    exc = next(e for e in payload["exceptions"] if e["action"] == "alternate_supplier" and e["defer_po_ids"])
    s = g.invoke(Command(resume={exc["exception_id"]: True}), cfg)
    pos = pd.DataFrame(s["pos"]).set_index("po_id")
    new = pos.loc[f"{exc['exception_id']}-PO"]
    assert new.decision == "approved" and new.qty == exc["quantity"]
    assert (pos.loc[exc["defer_po_ids"], "decision"] == "deferred").all()
    assert pos[pos.decision == "approved"].value.sum() <= s["budget"] + 1e-6
    assert s["kpis"]["pos_total"] == 466, "cycle KPIs exclude resolution orders"


def test_paused_run_survives_a_new_process(tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    run_id, s = service.start_cycle(
        "retail", interactive=True, investigator="rules", graph=service.open_graph(db)
    )
    assert service.pending_approval(s)
    restored = service.load_state(run_id, graph=service.open_graph(db))
    payload = service.pending_approval(restored)
    assert payload and payload["pending"]
    answers = {p["po_id"]: True for p in payload["pending"]}
    final = service.resume_cycle(run_id, answers, graph=service.open_graph(db))
    assert service.pending_approval(final) is None
    assert all(d["decision"] != "pending" for d in final["decisions"] if d["kind"] == "po")


def test_run_record(tmp_path, monkeypatch):
    monkeypatch.setattr(service.config, "OUT", tmp_path)
    run_id, s = service.start_cycle(
        "retail", investigator="rules", graph=service.open_graph(tmp_path / "c.sqlite")
    )
    out = service.save_run(run_id, s)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["kpis"]["pos_total"] == 223
    assert (tmp_path / "retail" / "LATEST").read_text().strip() == run_id
    outbox = [json.loads(line) for line in (out / "outbox.jsonl").read_text().splitlines()]
    erp = [m for m in outbox if m["channel"] == "erp"]
    assert len(erp) == sum(p["decision"] == "approved" for p in s["pos"])
    assert all(m["status"] == "accepted" and m["erp_reference"] for m in erp)
    assert {"trace.jsonl", "decision_log.jsonl", "exceptions.json", "run_report.md"} <= {
        p.name for p in out.iterdir()
    }


def test_outbox_records_failed_delivery_after_retries():
    pos = [
        {
            "po_id": "PO-1",
            "sku": "X",
            "source": "s",
            "qty": 1,
            "unit_cost": 1.0,
            "value": 1.0,
            "decision": "approved",
        }
    ]
    out = build_outbox("r", pos, ["Finance: note"], erp=MockTransport("erp", fail_rate=1.0))
    assert out[0]["status"] == "failed" and out[0]["attempts"] == 3
    assert out[1]["status"] == "delivered"


def test_briefing_numbers_must_come_from_the_facts():
    facts = {"kpis": {"touchless_po_rate": 0.883, "pos_total": 223}}
    assert ungrounded_numbers("223 POs, 88.3% touchless", facts) == set()
    assert ungrounded_numbers("223 POs saving 41,500 a month", facts) == {41500.0}


def test_invalid_payloads_keep_the_run_paused_until_a_valid_one():
    g, cfg, _, payload = _paused("retail")
    for _ in range(4):
        s = g.invoke(Command(resume={"PO-9999": True}), cfg)
        retry = s["__interrupt__"][0].value
        assert retry["errors"] and all(p["po_id"] != "PO-9999" for p in retry["pending"])
    assert [p["po_id"] for p in retry["pending"]] == [p["po_id"] for p in payload["pending"]]
    first = payload["pending"][0]["po_id"]
    s = g.invoke(Command(resume={first: True}), cfg)
    assert "__interrupt__" not in s
    assert {d["id"]: d["decision"] for d in s["decisions"]}[first] == "approved"


def test_approving_everything_never_exceeds_the_budget():
    g, cfg, s, payload = _paused("lubricants")
    answers = {p["po_id"]: True for p in payload["pending"]}
    answers |= {e["exception_id"]: True for e in payload["exceptions"]}
    s = g.invoke(Command(resume=answers), cfg)
    approved = pd.DataFrame(s["pos"]).query("decision == 'approved'")
    assert approved.value.sum() <= s["budget"] + 1e-6


def test_only_live_routine_orders_are_deferred_by_a_resolution():
    from supply_planning.graph import _deferral_targets

    pos = pd.DataFrame(
        {"po_id": ["A", "B", "C"], "decision": ["approved", "pending", "rejected"], "value": [1.0, 2.0, 3.0]}
    )
    exc = {"recommendation": {"action": "alternate_supplier", "defer_po_ids": ["A", "B", "C"]}}
    assert list(_deferral_targets(pos, exc).po_id) == ["A", "B"]
    exc["recommendation"]["action"] = "transfer"
    assert _deferral_targets(pos, exc).empty
