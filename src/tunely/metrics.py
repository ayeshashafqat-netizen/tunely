"""Online aggregation: running estimates with confidence ranges after every chunk.

Each chunk a worker returns per-sample metric values. We keep only sufficient
statistics per (run, metric) — count, sum, sum of squares, and whether every
value so far was 0/1 — so estimates can be updated chunk by chunk and merged
cheaply.

Confidence ranges:
  * 0/1 metrics (hit@k, exact match, judge pass/fail): Wilson score interval.
  * other metrics: normal interval on the mean using the sample std.
  * if the total population size is known (we are evaluating a fixed dataset,
    so after seeing n of N samples the uncertainty shrinks to zero at n = N),
    a finite population correction is applied.

``cost_per_sample`` (USD) and ``seconds_per_sample`` are always added as objectives.

Scalar metrics (e.g. a training loss logged once per chunk) can be reported
as ``n=1`` samples; their "estimate" is then the mean over chunks, and
``last`` holds the most recent value.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping

Z_95 = 1.959963984540054


@dataclass
class MetricStats:
    n: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    binary: bool = True
    last: float | None = None

    def add(self, values: Iterable[float]) -> None:
        for v in values:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            v = float(v)
            self.n += 1
            self.total += v
            self.total_sq += v * v
            if v not in (0.0, 1.0):
                self.binary = False
            self.last = v

    def merge(self, other: "MetricStats") -> None:
        self.n += other.n
        self.total += other.total
        self.total_sq += other.total_sq
        self.binary = self.binary and other.binary
        if other.last is not None:
            self.last = other.last

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping) -> "MetricStats":
        return cls(**{k: d[k] for k in ("n", "total", "total_sq", "binary", "last") if k in d})

    # ------------------------------------------------------------------ estimate

    def estimate(self, population: int | None = None, z: float = Z_95) -> dict:
        """Return ``{"mean", "lo", "hi", "n", "last"}``. Interval is ~95% by default."""
        n = self.n
        if n == 0:
            return {"mean": None, "lo": None, "hi": None, "n": 0, "last": None}
        mean = self.total / n
        fpc = 1.0
        if population and population > 1 and n <= population:
            fpc = math.sqrt(max(0.0, (population - n) / (population - 1)))

        if self.binary:
            lo, hi = _wilson(mean, n, z, fpc)
        else:
            if n > 1:
                var = max(0.0, (self.total_sq - n * mean * mean) / (n - 1))
                half = z * math.sqrt(var / n) * fpc
            else:
                half = math.inf
            lo, hi = mean - half, mean + half
        return {"mean": mean, "lo": _finite(lo), "hi": _finite(hi), "n": n, "last": self.last}


def _finite(x: float) -> float | None:
    return None if math.isinf(x) or math.isnan(x) else x


def _wilson(p: float, n: int, z: float, fpc: float) -> tuple[float, float]:
    # Wilson score interval with the variance term scaled by the FPC.
    z_eff = z * fpc
    denom = 1 + z_eff * z_eff / n
    centre = (p + z_eff * z_eff / (2 * n)) / denom
    half = z_eff * math.sqrt(p * (1 - p) / n + z_eff * z_eff / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class RunStats:
    """All metric stats for one run, plus cost / time accounting."""

    metrics: dict[str, MetricStats] = field(default_factory=dict)
    cost: float = 0.0
    seconds: float = 0.0
    samples: int = 0

    def add_chunk(self, values: Mapping[str, Iterable[float]], cost: float, seconds: float, samples: int):
        for name, vals in values.items():
            self.metrics.setdefault(name, MetricStats()).add(vals)
        self.cost += cost
        self.seconds += seconds
        self.samples += samples

    def estimates(self, population: int | None = None) -> dict[str, dict]:
        out = {name: st.estimate(population) for name, st in self.metrics.items()}
        # Cost and latency are always available as objectives for ranking / Pareto.
        # Spend per sample (not total spend, which would favour runs that were stopped early).
        per_cost = self.cost / self.samples if self.samples else None
        out["cost_per_sample"] = {"mean": per_cost, "lo": per_cost, "hi": per_cost, "n": self.samples,
                                  "last": per_cost}
        per_sample = self.seconds / self.samples if self.samples else None
        out["seconds_per_sample"] = {"mean": per_sample, "lo": per_sample, "hi": per_sample,
                                     "n": self.samples, "last": per_sample}
        return out


def aggregate_chunk_values(values: Mapping[str, Iterable[float]]) -> dict[str, dict]:
    """Per-chunk sufficient stats, stored with each chunk result."""
    out = {}
    for name, vals in values.items():
        st = MetricStats()
        st.add(vals)
        out[name] = st.to_dict()
    return out
