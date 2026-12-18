"""The in-notebook control panel: live table and buttons, driven the way a person would."""
import time

import pytest

pytest.importorskip("ipywidgets")

from tunely import Budget, Experiment, GridSearch
from tunely.notebook import Panel, render_panel_html
from tunely.simulated import SimulatedWorker


def test_panel_shows_live_runs_and_its_buttons_steer_the_experiment(store):
    exp = Experiment("panel", tracking=None, store=store, verbose=False)
    w = SimulatedWorker(seconds_per_sample=0.01, max_parallel=2)
    handle = exp.run(GridSearch({"x": [1, 2, 3], "y": 5}), worker=w, data=range(300), num_chunks=10,
                     budget=Budget(max_cost_usd=1, max_minutes=5), background=True)
    p = Panel(exp, refresh=0.2)
    try:
        time.sleep(0.4)
        p.update()
        assert "panel" in p.view.value and "#1" in p.view.value
        assert "of $1" in p.view.value and "of 5 min" in p.view.value   # spend and time against the limits
        assert "<th style='text-align:left;padding:3px 8px'>x</th>" in p.view.value  # only varying keys shown
        assert "<th style='text-align:left;padding:3px 8px'>y</th>" not in p.view.value

        p.run_picker.value = 1
        p._stop(None)                                   # what the Stop button calls
        assert store.get_run(1)["status"] == "stopped"
        assert "applied" in p.message.value or "stopped" in p.message.value

        p.run_picker.value = 2
        p.overrides.value = '{"x": 9}'
        p._clone(None)
        assert "new run #" in p.message.value

        p.overrides.value = "{not json"
        p._clone(None)
        assert "must be JSON" in p.message.value

        p.run_picker.value = 1
        p._resume(None)
        assert store.get_run(1)["status"] == "active"
        res = handle.wait(timeout=60)
        assert res.status == "completed"
        p.update()
        assert "completed" in p.view.value
    finally:
        p.close()


def test_panel_before_the_experiment_starts(store):
    p = Panel(Experiment("not-started", tracking=None, store=store, verbose=False), refresh=60)
    try:
        assert "background=True" in p.view.value
    finally:
        p.close()


def test_render_without_goals_or_budget(store):
    exp = Experiment("plain", tracking=None, store=store, verbose=False)
    res = exp.run({"x": 1}, worker=SimulatedWorker(seconds_per_sample=0), data=range(20), num_chunks=2)
    html = render_panel_html(res)
    assert "completed" in html and "spent" in html
