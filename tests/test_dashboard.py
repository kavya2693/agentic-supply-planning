import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_dashboard_renders_latest_run(tmp_path, monkeypatch):
    from supply_planning import service

    monkeypatch.setattr(service.config, "OUT", tmp_path)
    monkeypatch.setattr(service.config, "CHECKPOINT_DB", tmp_path / "c.sqlite")
    run_id, state = service.start_cycle(
        "retail", investigator="rules", graph=service.open_graph(tmp_path / "c.sqlite")
    )
    service.save_run(run_id, state)
    at = AppTest.from_file("../dashboard/app.py", default_timeout=120).run()
    assert not at.exception
    assert {m.label for m in at.metric} >= {"Purchase orders", "Touchless", "Projected fill rate"}
    assert next(t.label for t in at.tabs) == "Exceptions"
