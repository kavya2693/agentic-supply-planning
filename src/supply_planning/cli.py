"""Run one planning cycle.

supply-planning                          # retail; large POs and exception resolutions wait in the queue
supply-planning --domain lubricants      # same agents on a lubricants range
supply-planning --interactive            # pause and ask the planner for each pending decision
supply-planning --pause                  # pause for approval, persist the run and exit
supply-planning --resume RUN_ID --decisions decisions.json   # finish a paused run
supply-planning --investigator rules     # never call a model, even if one is configured
supply-planning --refresh                # regenerate data and retrain the forecaster first

Without --interactive or --pause the graph does not stop: items that need a planner are
left pending and written to approval_queue.csv."""

import argparse
import json
import sys

from supply_planning import service
from supply_planning.config import DEFAULT_DOMAIN
from supply_planning.data import generate
from supply_planning.domains import DOMAINS


def _ask(payload: dict) -> dict:
    for err in payload.get("errors") or []:
        print(f"  rejected: {err}")
    answers = {}
    pending, excs = payload.get("pending") or [], payload.get("exceptions") or []
    if pending:
        print(f"\n{len(pending)} purchase orders need a planner decision:")
    for p in pending:
        label = f"{p['po_id']} {p['sku']} {p['status']:8} qty {p['qty']:>6} value {p['value']:>10,.0f}"
        answers[p["po_id"]] = input(f"  {label}  approve? [y/N] ").strip().lower() == "y"
    if excs:
        print(f"\n{len(excs)} exception resolutions need a planner decision:")
    for e in excs:
        label = (
            f"{e['exception_id']} {e['sku']} {e['action']} qty {e['quantity']} spend {e['spend']:,.0f} "
            f"protects {e['units_protected']:,.0f} units"
        )
        if e["defer_po_ids"]:
            label += f", defers {', '.join(e['defer_po_ids'])}"
        answers[e["exception_id"]] = input(f"  {label}  approve? [y/N] ").strip().lower() == "y"
    return answers


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true")
    mode.add_argument("--pause", action="store_true")
    mode.add_argument("--resume", metavar="RUN_ID")
    ap.add_argument("--decisions", help="JSON file of {id: true/false} for --resume")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--domain", choices=sorted(DOMAINS), default=DEFAULT_DOMAIN)
    ap.add_argument("--investigator", choices=["auto", "rules"], default="auto")
    args = ap.parse_args()

    graph = service.open_graph()
    if args.resume:
        if not args.decisions:
            ap.error("--resume needs --decisions")
        with open(args.decisions) as f:
            answers = json.load(f)
        run_id, state = args.resume, service.resume_cycle(args.resume, answers, graph)
    else:
        if args.refresh:
            generate(args.domain)
        run_id, state = service.start_cycle(
            args.domain,
            interactive=args.interactive or args.pause,
            refresh=args.refresh,
            investigator=args.investigator,
            graph=graph,
        )

    while (payload := service.pending_approval(state)) and args.interactive:
        state = service.resume_cycle(run_id, _ask(payload), graph)

    out = service.save_run(run_id, state)
    if payload := service.pending_approval(state):
        if payload.get("errors"):
            print("Decisions rejected:\n  " + "\n  ".join(payload["errors"]), file=sys.stderr)
        n = len(payload["pending"]) + len(payload["exceptions"])
        print(f"Run {run_id} is waiting for {n} planner decisions. Queue: {out / 'approval_queue.csv'}")
        print(f"Finish it with: supply-planning --resume {run_id} --decisions decisions.json")
        return
    print(service.render_report(state))
    print(f"\nRun record: {out}")


if __name__ == "__main__":
    main()
