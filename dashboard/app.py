"""Planning cycle dashboard: run a cycle, review exceptions and their investigation trace,
approve or reject pending items, and inspect decisions, simulated ERP/email messages and
model usage. Reads versioned run records from outputs/<domain>/runs/.

uv run --group dashboard streamlit run dashboard/app.py
"""

import json

import pandas as pd
import streamlit as st

from supply_planning import config, service
from supply_planning.domains import DOMAINS

st.set_page_config(page_title="Supply planning", layout="wide")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _table(rows, columns=None):
    df = pd.DataFrame(rows)
    if columns and len(df):
        df = df[[c for c in columns if c in df.columns]]
    st.dataframe(df, width="stretch", hide_index=True)


with st.sidebar:
    domain = st.selectbox("Range", sorted(DOMAINS), index=sorted(DOMAINS).index(config.DEFAULT_DOMAIN))
    st.subheader("New cycle")
    use_model = st.toggle(
        "Model investigator",
        value=False,
        help="Uses the configured LLM provider (OpenAI, OpenRouter or Ollama) for exception "
        "investigation. Off: the rule-based playbook, no model calls.",
    )
    pause = st.toggle("Pause for planner approval", value=True)
    if st.button("Run cycle", type="primary"):
        with st.spinner("Running agents"):
            run_id, state = service.start_cycle(
                domain, interactive=pause, investigator="auto" if use_model else "rules"
            )
            service.save_run(run_id, state)
        st.session_state["run_id"] = run_id

    runs = service.list_runs(domain)
    if not runs:
        st.info("No runs yet for this range.")
        st.stop()
    ids = [r["run_id"] for r in runs]
    chosen = st.session_state.get("run_id")
    run_id = st.selectbox("Run", ids, index=ids.index(chosen) if chosen in ids else 0)

out = service.run_dir(domain, run_id)
manifest = json.loads((out / "manifest.json").read_text())
st.title("Supply planning cycle")
st.caption(
    f"Run {run_id} · {manifest['status'].replace('_', ' ')} · commit {manifest.get('git_commit') or 'n/a'} · "
    "synthetic data; ERP and email delivery are simulated"
)

if manifest["status"] == "awaiting_approval":
    state = service.load_state(run_id)
    payload = service.pending_approval(state)
    if payload:
        st.subheader("Awaiting planner approval")
        for err in payload.get("errors") or []:
            st.error(err)
        with st.form("approvals"):
            answers = {}
            if payload["pending"]:
                st.markdown("**Purchase orders**")
                for p in payload["pending"]:
                    answers[p["po_id"]] = st.checkbox(
                        f"{p['po_id']} · {p['sku']} · {p['status']} · qty {p['qty']:,} · "
                        f"value {p['value']:,.0f} · {p['route']}",
                        key=p["po_id"],
                    )
            if payload["exceptions"]:
                st.markdown("**Exception resolutions**")
                for e in payload["exceptions"]:
                    defer = f" · defers {', '.join(e['defer_po_ids'])}" if e["defer_po_ids"] else ""
                    answers[e["exception_id"]] = st.checkbox(
                        f"{e['exception_id']} · {e['sku']} · {e['action']} {e['supplier'] or ''} · "
                        f"qty {e['quantity']:,} · spend {e['spend']:,.0f} · "
                        f"protects {e['units_protected']:,.0f} units{defer}",
                        key=e["exception_id"],
                        help=e["rationale"],
                    )
            if st.form_submit_button("Submit decisions (unchecked items are rejected)"):
                state = service.resume_cycle(run_id, answers)
                service.save_run(run_id, state)
                st.rerun()
    st.stop()

k = manifest["kpis"]
cols = st.columns(6)
cols[0].metric("Purchase orders", k.get("pos_total", 0))
cols[1].metric("Touchless", f"{k.get('touchless_po_rate', 0):.0%}")
cols[2].metric(
    "Projected fill rate",
    f"{k.get('fill_rate_with_approved', k['fill_rate_no_action']):.1%}",
    help="Against the P50 forecast over the protection window, with approved orders. A projection, "
    "not achieved service.",
)
cols[3].metric("Budget used", f"{k.get('budget_used', 0):.0%}")
cols[4].metric("DIO", f"{k['dio_days']} days")
cols[5].metric(
    "Exceptions", k.get("exceptions_investigated", 0), help=f"escalated: {k.get('exceptions_escalated', 0)}"
)

tabs = st.tabs(["Exceptions", "Purchase orders", "Decisions", "Outbox", "Trace and model usage", "Report"])

with tabs[0]:
    excs = json.loads((out / "exceptions.json").read_text())
    _table(
        [
            {
                "exception": e["exception_id"],
                "sku": e["sku"],
                "kind": e["kind"],
                "investigator": e["investigator"],
                "resolution": e["recommendation"]["action"],
                "policy": e["policy"]["outcome"],
                "decision": e["decision"],
                "units protected": e["policy"]["units_protected"],
                "order value": e["policy"]["spend"],
                "added cost": e["policy"]["cost"],
            }
            for e in excs
        ]
    )
    st.caption("Added cost: transfer cost, or the premium over the primary supplier's price.")
    for e in excs:
        title = f"{e['exception_id']} · {e['sku']} · {e['kind']} → {e['recommendation']['action']}"
        with st.expander(title):
            st.markdown(
                f"**Investigator:** {e['investigator']}" + (f" ({e['note']})" if e.get("note") else "")
            )
            st.markdown("**Tool calls, in order**")
            st.code("\n".join(f"{c['tool']}({json.dumps(c['args'])})" for c in e["tool_calls"]))
            st.markdown("**Recommendation**")
            st.json(e["recommendation"], expanded=False)
            st.markdown("**Policy check**")
            st.json(e["policy"], expanded=False)

with tabs[1]:
    po_path = out / "purchase_orders.csv"
    if po_path.exists():
        pos = pd.read_csv(po_path)
        st.bar_chart(pos.route.value_counts())
        _table(pos, ["po_id", "sku", "family", "source", "status", "qty", "value", "route", "decision"])

with tabs[2]:
    _table(
        _read_jsonl(out / "decision_log.jsonl"),
        ["id", "kind", "decision", "decided_by", "value", "route", "reason"],
    )

with tabs[3]:
    st.caption("Simulated transports: messages are recorded, not sent.")
    _table(
        [
            {
                **{k_: m[k_] for k_ in ("message_id", "channel", "operation", "status", "attempts")},
                "reference": m.get("erp_reference"),
            }
            for m in _read_jsonl(out / "outbox.jsonl")
        ]
    )

with tabs[4]:
    trace = pd.DataFrame(_read_jsonl(out / "trace.jsonl"))
    if len(trace):
        st.bar_chart(trace.groupby("node").duration_ms.sum())
    usage = k.get("llm") or {}
    st.markdown(
        f"Model calls: {usage.get('calls', 0)} · tokens in/out: {usage.get('input_tokens', 0):,} / "
        f"{usage.get('output_tokens', 0):,} · cost ${usage.get('cost_usd', 0):.4f}"
    )
    _table(_read_jsonl(out / "llm_usage.jsonl"))

with tabs[5]:
    report = out / "run_report.md"
    if report.exists():
        st.markdown(report.read_text())
