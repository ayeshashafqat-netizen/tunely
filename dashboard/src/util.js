// Formatting and small data helpers shared across panels.

export const NO_RANGE_METRICS = new Set(["cost_per_sample", "seconds_per_sample"]);

const MIN_HINTS = /(cost|latency|seconds|time|loss|error|perplexity|ppl|_ms$|tokens)/i;

/** Direction for a metric: explicit goals first, then a name-based guess. */
export function directionFor(metric, ...goalLists) {
  for (const goals of goalLists) {
    const g = (goals || []).find((x) => x.metric === metric);
    if (g) return g.direction || "max";
  }
  return MIN_HINTS.test(metric) ? "min" : "max";
}

export function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 10000) return Math.round(v).toLocaleString();
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(Math.max(0, digits - 1));
  if (a >= 0.001) return v.toPrecision(digits);
  return v.toExponential(1);
}

export function fmtMetric(metric, v) {
  if (v === null || v === undefined) return "—";
  if (metric === "cost_per_sample") return fmtUsd(v);
  return fmtNum(v);
}

export function fmtUsd(v) {
  if (v === null || v === undefined) return "—";
  if (v === 0) return "$0";
  if (Math.abs(v) < 0.01) return "$" + v.toFixed(4);
  if (Math.abs(v) < 100) return "$" + v.toFixed(2);
  return "$" + Math.round(v).toLocaleString();
}

export function fmtDuration(s) {
  if (s === null || s === undefined) return "—";
  s = Math.max(0, s);
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${Math.round(s % 60)}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export function fmtTime(ts) {
  if (!ts) return "—";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function fmtDateTime(ts) {
  if (!ts) return "—";
  const d = new Date(ts * 1000);
  return d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function timeAgo(ts) {
  if (!ts) return "";
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

/** Flatten a nested config into {"a.b": value}. */
export function flatten(obj, prefix = "", out = {}) {
  if (obj === null || typeof obj !== "object" || Array.isArray(obj)) {
    if (prefix) out[prefix] = obj;
    return out;
  }
  const keys = Object.keys(obj);
  if (keys.length === 0 && prefix) out[prefix] = obj;
  for (const k of keys) flatten(obj[k], prefix ? `${prefix}.${k}` : k, out);
  return out;
}

export function fmtValue(v) {
  if (v === null) return "null";
  if (typeof v === "string") return v.length > 22 ? v.slice(0, 9) + "…" + v.slice(-10) : v;
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

/** Keys whose flattened values differ between runs. */
export function varyingKeys(flatConfigs) {
  const seen = new Map();
  for (const fc of flatConfigs) {
    for (const [k, v] of Object.entries(fc)) {
      const s = JSON.stringify(v);
      if (!seen.has(k)) seen.set(k, new Set());
      seen.get(k).add(s);
    }
  }
  const keys = [];
  for (const [k, vals] of seen) {
    const presentEverywhere = flatConfigs.every((fc) => k in fc);
    if (vals.size > 1 || !presentEverywhere) keys.push(k);
  }
  return keys;
}

export function est(run, metric) {
  return (run && run.estimates && run.estimates[metric]) || null;
}

export function meanOf(run, metric) {
  const e = est(run, metric);
  return e && e.mean !== null && e.mean !== undefined ? e.mean : null;
}

/** "Nice" axis ticks for [lo, hi]. */
export function niceTicks(lo, hi, count = 5) {
  if (lo === hi) {
    const pad = Math.abs(lo) * 0.1 || 1;
    lo -= pad;
    hi += pad;
  }
  const span = hi - lo;
  const step0 = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
  return { ticks, lo: start, hi: end };
}

export function fmtTick(v) {
  const a = Math.abs(v);
  if (a >= 10000) return (v / 1000).toFixed(a >= 100000 ? 0 : 1).replace(/\.0$/, "") + "K";
  if (a >= 1000) return Math.round(v).toLocaleString();
  return +v.toPrecision(4) + "";
}
