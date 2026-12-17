from tunely.agent import Goal
from tunely.ranking import rank_runs


def run(i, acc, lo, hi, cost):
    return {"id": i, "estimates": {"accuracy": {"mean": acc, "lo": lo, "hi": hi},
                                   "cost_per_sample": {"mean": cost, "lo": cost, "hi": cost}}}


GOALS = [Goal("accuracy"), Goal("cost_per_sample", "min")]


def test_overlapping_ranges_are_a_tie_and_the_next_goal_decides():
    # The demo case: a run stopped after 4 chunks has a higher mean, but its range overlaps the
    # finished run's, and it costs more. The cheaper finished run should rank first.
    stopped = run(15, 0.7767, 0.742, 0.808, 0.0014)
    finished = run(21, 0.7617, 0.762, 0.762, 0.0010)
    assert [r["id"] for r in rank_runs([stopped, finished], GOALS)] == [21, 15]


def test_clear_winner_on_first_goal_ignores_cost():
    better = run(1, 0.90, 0.88, 0.92, 0.009)
    cheaper = run(2, 0.70, 0.68, 0.72, 0.001)
    assert [r["id"] for r in rank_runs([cheaper, better], GOALS)] == [1, 2]


def test_single_goal_orders_by_mean_and_missing_metric_sorts_last():
    a, b = run(1, 0.5, 0.4, 0.6, 0.1), run(2, 0.55, 0.45, 0.65, 0.1)
    none = {"id": 3, "estimates": {}}
    assert [r["id"] for r in rank_runs([none, a, b], [Goal("accuracy")])] == [2, 1, 3]


def test_ranges_missing_falls_back_to_strict_order():
    a = {"id": 1, "estimates": {"accuracy": {"mean": 0.8}, "cost_per_sample": {"mean": 0.5}}}
    b = {"id": 2, "estimates": {"accuracy": {"mean": 0.7}, "cost_per_sample": {"mean": 0.1}}}
    assert [r["id"] for r in rank_runs([b, a], GOALS)] == [1, 2]


def test_a_wide_leader_does_not_pull_in_a_run_that_another_run_clearly_beats():
    # Demo case 2: run 70 overlaps the wide-range leader but is clearly below run 21,
    # so it can't be best, however cheap it is.
    wide_leader = run(15, 0.7767, 0.742, 0.808, 0.0014)
    finished = run(21, 0.7617, 0.762, 0.762, 0.0010)
    cheap_but_worse = run(70, 0.7227, 0.694, 0.750, 0.0003)
    ranked = [r["id"] for r in rank_runs([cheap_but_worse, wide_leader, finished], GOALS)]
    assert ranked[0] == 21 and ranked.index(70) > ranked.index(15)
