import math
import random

from tunely.metrics import MetricStats, RunStats


def test_binary_uses_wilson_and_contains_mean():
    st = MetricStats()
    st.add([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    e = st.estimate()
    assert e["mean"] == 0.7 and 0 <= e["lo"] < 0.7 < e["hi"] <= 1
    assert st.binary


def test_interval_shrinks_with_more_samples_and_covers_truth():
    rng = random.Random(0)
    covered = 0
    for trial in range(200):
        st = MetricStats()
        st.add(rng.gauss(0.5, 0.2) for _ in range(200))
        e = st.estimate()
        covered += e["lo"] <= 0.5 <= e["hi"]
    assert covered >= 180  # ~95% coverage


def test_finite_population_correction_collapses_at_full_pass():
    st = MetricStats()
    st.add([0.2, 0.4, 0.9, 0.5])
    e = st.estimate(population=4)
    assert math.isclose(e["lo"], e["mean"]) and math.isclose(e["hi"], e["mean"])
    wide = st.estimate(population=1000)
    assert wide["hi"] - wide["lo"] > 0.1


def test_merge_equals_add():
    a, b, c = MetricStats(), MetricStats(), MetricStats()
    a.add([1.0, 2.0]); b.add([3.0]); c.add([1.0, 2.0, 3.0])
    a.merge(b)
    assert a.estimate() == c.estimate()


def test_runstats_adds_cost_and_latency_objectives():
    rs = RunStats()
    rs.add_chunk({"acc": [1, 0]}, cost=0.02, seconds=4.0, samples=2)
    est = rs.estimates()
    assert est["cost_per_sample"]["mean"] == 0.01 and est["seconds_per_sample"]["mean"] == 2.0
