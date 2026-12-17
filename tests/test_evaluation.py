import pytest

from supply_planning import evaluation as ev
from supply_planning.data import load
from supply_planning.domains import DOMAINS
from supply_planning.forecast import load_forecast

DOMAIN_NAMES = sorted(DOMAINS)
SKU_SAMPLE = 200  # a fixed subset keeps model training to a few seconds per origin


@pytest.fixture(scope="module")
def retail_run():
    skus, sales, _ = load("retail")
    panel = ev.prepare(skus, sales, "retail", n_skus=SKU_SAMPLE)
    models = ev.fit_origins(panel, ev.backtest_origins(panel, n_origins=2))
    return panel, models, ev.rolling_backtest(panel, models)


@pytest.fixture(scope="module", params=DOMAIN_NAMES)
def scenarios(request):
    skus, sales, inv = load(request.param)
    fc, _ = load_forecast(skus, sales, request.param)
    return {s["scenario"]: s for s in ev.stress_scenarios(skus, inv, fc, request.param)}


def test_backtest_origins_end_at_the_holdout_origin():
    skus, sales, _ = load("retail")
    panel = ev.prepare(skus, sales, "retail", n_skus=10)
    n_weeks = panel.units.shape[1]
    origins = ev.backtest_origins(panel, n_origins=6, step=4)
    assert origins == [n_weeks - 1 - ev.HORIZON - 4 * k for k in range(5, -1, -1)]


def test_rolling_backtest_reports_each_origin_and_beats_seasonal_naive(retail_run):
    _, models, bt = retail_run
    for variant in ("known_promo", "no_promo"):
        rows = bt[variant]["origins"]
        assert [r["origin"] for r in rows] == sorted(models)
        avg = bt[variant]["average"]
        assert avg["wape_model_p50"] < avg["wape_seasonal_naive"]
        assert 0 < avg["p90_coverage"] <= 1


def test_unknown_promotions_do_not_improve_accuracy(retail_run):
    _, _, bt = retail_run
    known, unknown = bt["known_promo"]["average"], bt["no_promo"]["average"]
    assert unknown["wape_model_p50"] >= known["wape_model_p50"]
    # Demand on promo weeks is under-forecast when the promo flag is set to 0.
    assert unknown["bias_p50"] < known["bias_p50"]


def test_family_wape_covers_every_family(retail_run):
    panel, _, bt = retail_run
    families = {r["family"] for r in bt["families"]}
    assert families == set(panel.meta.family)
    assert all(r["wape_model_p50"] > 0 for r in bt["families"])


def test_budget_stress_defers_more_and_stays_within_budget(scenarios):
    base = scenarios["baseline"]
    cuts = [scenarios[f"budget_x{f}"] for f in (0.75, 0.5, 0.25)]
    for s in scenarios.values():
        assert s["funded_value"] <= s["budget"]
    deferred = [s["pos_deferred_budget"] for s in [base, *cuts]]
    assert deferred == sorted(deferred)
    for s in cuts:
        if s["budget"] < base["funded_value"]:
            assert s["pos_deferred_budget"] > base["pos_deferred_budget"]
    assert cuts[1]["budget"] == pytest.approx(0.5 * base["budget"], rel=0.01)


def test_supplier_delay_hurts_service(scenarios):
    base, delay = scenarios["baseline"], scenarios["supplier_delay"]
    assert (
        delay["critical"] > base["critical"]
        or delay["fill_rate_with_approved"] < base["fill_rate_with_approved"]
    )


def test_demand_spike_raises_po_count(scenarios):
    assert scenarios["demand_spike"]["pos_total"] > scenarios["baseline"]["pos_total"]


def test_policy_simulation_places_orders_and_reports_realised_fill(retail_run):
    panel, models, _ = retail_run
    sim = ev.simulate_policy(panel, models, weeks=12)
    assert 0 < sim["realised_fill_rate"] <= 1
    assert 0 < sim["projected_fill_rate"] <= 1
    assert 0 < sim["projected_fill_rate_exact_pipeline"] <= 1
    assert sim["orders_placed"] > 0
    assert len(sim["cycles"]) == 12 // ev.REVIEW_WEEKS
    assert all(0 <= c["realised_fill_rate"] <= 1 for c in sim["cycles"])
