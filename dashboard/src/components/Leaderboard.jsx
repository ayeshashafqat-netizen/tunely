import { Fragment, useMemo, useState } from "react";
import { NO_RANGE_METRICS, est, flatten, fmtMetric, fmtUsd, fmtValue, meanOf, varyingKeys } from "../util.js";
import { StatusPill, Swatch } from "./Bits.jsx";

const STATUSES = ["all", "active", "stopped", "completed", "failed"];

export default function Leaderboard({
  runs,
  metrics,
  numChunks,
  primary,
  dirOf,
  sort,
  setSort,
  ranking,
  front,
  colorMap,
  focusId,
  pinnedId,
  onHover,
  onPick,
  live,
  pending,
  onAction,
  statusFilter,
  setStatusFilter,
}) {
  const [expanded, setExpanded] = useState(() => new Set());
  const toggle = (id) =>
    setExpanded((s) => {
      const n = new Set(s);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  const flat = useMemo(() => new Map(runs.map((r) => [r.id, flatten(r.config || {})])), [runs]);
  const varying = useMemo(() => varyingKeys([...flat.values()]), [flat]);
  const rankPos = useMemo(() => new Map(ranking.map((rid, i) => [rid, i + 1])), [ranking]);
  const frontSet = useMemo(() => new Set(front), [front]);

  const counts = useMemo(() => {
    const c = { all: runs.length };
    for (const r of runs) c[r.status] = (c[r.status] || 0) + 1;
    return c;
  }, [runs]);

  const rows = useMemo(() => {
    const list = statusFilter === "all" ? [...runs] : runs.filter((r) => r.status === statusFilter);
    const k = sort.key;
    const mult = sort.dir === "asc" ? 1 : -1;
    const val = (r) => {
      if (k === "rank") return rankPos.get(r.id) ?? null;
      if (k === "id") return r.id;
      if (k === "progress") return r.chunks_done;
      if (k === "spent") return r.cost_usd;
      return meanOf(r, k);
    };
    list.sort((a, b) => {
      const va = val(a);
      const vb = val(b);
      if (va === null && vb === null) return a.id - b.id;
      if (va === null || va === undefined) return 1; // missing values always last
      if (vb === null || vb === undefined) return -1;
      if (va === vb) return a.id - b.id;
      return (va < vb ? -1 : 1) * (k === "rank" ? 1 : mult);
    });
    return list;
  }, [runs, statusFilter, sort, rankPos]);

  const headerSort = (key, defaultDir) => {
    if (sort.key === key && key !== "rank") setSort({ key, dir: sort.dir === "asc" ? "desc" : "asc" });
    else setSort({ key, dir: defaultDir });
  };
  const arrow = (key) => (sort.key === key ? (key === "rank" ? " ▲" : sort.dir === "asc" ? " ▲" : " ▼") : "");
  const ariaSort = (key) =>
    sort.key === key ? (sort.dir === "asc" || key === "rank" ? "ascending" : "descending") : "none";

  return (
    <div className="leaderboard">
      <div className="lb-toolbar">
        <div className="chips" role="group" aria-label="Filter by run status">
          {STATUSES.map((s) => (
            <button
              key={s}
              className={"chip" + (statusFilter === s ? " chip-active" : "")}
              onClick={() => setStatusFilter(s)}
              disabled={s !== "all" && !counts[s]}
            >
              {s} <span className="chip-count">{counts[s] || 0}</span>
            </button>
          ))}
        </div>
        <span className="muted small">
          Sorted by{" "}
          <strong>
            {sort.key === "rank"
              ? "the ranking above"
              : sort.key === "spent"
                ? "spend"
                : sort.key}
          </strong>
          {sort.key !== "rank" && ` (${sort.dir === "asc" ? "ascending" : "descending"})`} · click a column header to
          sort
        </span>
      </div>
      <div className="table-wrap lb-wrap">
        <table className="table lb-table">
          <thead>
            <tr>
              <th aria-sort={ariaSort("rank")}>
                <button className="th-btn" onClick={() => headerSort("rank", "asc")}>
                  Rank{arrow("rank")}
                </button>
              </th>
              <th aria-sort={ariaSort("id")}>
                <button className="th-btn" onClick={() => headerSort("id", "asc")}>
                  Run{arrow("id")}
                </button>
              </th>
              <th>Status</th>
              <th>Origin</th>
              <th aria-sort={ariaSort("progress")}>
                <button className="th-btn" onClick={() => headerSort("progress", "desc")}>
                  Progress{arrow("progress")}
                </button>
              </th>
              {metrics.map((m) => (
                <th key={m} className={"num" + (m === primary ? " th-primary" : "")} aria-sort={ariaSort(m)}>
                  <button
                    className="th-btn"
                    onClick={() => headerSort(m, dirOf(m) === "max" ? "desc" : "asc")}
                    title={`${m} — ${dirOf(m) === "max" ? "higher" : "lower"} is better. Click to sort.`}
                  >
                    {m}
                    {arrow(m)}
                  </button>
                  <div className="th-sub">{dirOf(m) === "max" ? "max" : "min"}{NO_RANGE_METRICS.has(m) ? "" : " · [95% range]"}</div>
                </th>
              ))}
              <th className="num" aria-sort={ariaSort("spent")}>
                <button className="th-btn" onClick={() => headerSort("spent", "desc")}>
                  Spent{arrow("spent")}
                </button>
              </th>
              {live && <th>Actions</th>}
              <th>Config {varying.length > 0 && <span className="th-sub">(keys that vary)</span>}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const color = colorMap.get(r.id);
              const isFocus = focusId === r.id;
              const isOpen = expanded.has(r.id);
              const fc = flat.get(r.id) || {};
              const progress = numChunks ? Math.min(1, r.chunks_done / numChunks) : 0;
              const busy = pending[r.id];
              return (
                <Fragment key={r.id}>
                  <tr
                    id={`run-row-${r.id}`}
                    className={
                      "lb-row" +
                      (isFocus ? " row-focus" : "") +
                      (pinnedId === r.id ? " row-pinned" : "") +
                      (r.status === "failed" ? " row-failed" : "") +
                      (r.status === "stopped" ? " row-stopped" : "")
                    }
                    onMouseEnter={() => onHover(r.id)}
                    onMouseLeave={() => onHover(null)}
                  >
                    <td className="num rank-cell">
                      {rankPos.has(r.id) ? rankPos.get(r.id) : <span className="muted">—</span>}
                      {frontSet.has(r.id) && (
                        <span className="front-tag" title="On the Pareto frontier">
                          ◆
                        </span>
                      )}
                    </td>
                    <td className="run-id-cell">
                      <button
                        className="expander"
                        aria-expanded={isOpen}
                        aria-label={`${isOpen ? "Collapse" : "Expand"} run ${r.id}`}
                        onClick={() => toggle(r.id)}
                      >
                        {isOpen ? "▾" : "▸"}
                      </button>
                      <Swatch color={color} />
                      <button className="link run-link" onClick={() => onPick(r.id)} title="Pin this run">
                        #{r.id}
                      </button>
                    </td>
                    <td>
                      <StatusPill status={r.status} small />
                    </td>
                    <td className="origin-cell">
                      <span className={`origin origin-${r.origin}`}>{r.origin}</span>
                      {r.parent_id !== null && r.parent_id !== undefined && (
                        <button className="link parent-link" onClick={() => onPick(r.parent_id)}>
                          ← #{r.parent_id}
                        </button>
                      )}
                      {!!r.warm_start && <span className="tag">warm</span>}
                    </td>
                    <td>
                      <div className="progress" title={`${r.chunks_done} of ${numChunks} chunks`}>
                        <div className={"progress-track" + (r.in_flight ? " in-flight" : "")}>
                          <div className="progress-fill" style={{ width: `${progress * 100}%` }} />
                        </div>
                        <span className="progress-label">
                          {r.chunks_done}/{numChunks}
                          {!!r.in_flight && <span className="spinner" aria-label="chunk in flight" />}
                        </span>
                      </div>
                    </td>
                    {metrics.map((m) => (
                      <MetricCell key={m} metric={m} e={est(r, m)} primary={m === primary} />
                    ))}
                    <td className="num">{fmtUsd(r.cost_usd)}</td>
                    {live && (
                      <td className="actions-cell">
                        {busy ? (
                          <span className="muted small">
                            <span className="spinner" /> {busy}…
                          </span>
                        ) : (
                          <div className="row-actions">
                            {r.status === "active" && (
                              <button className="btn btn-xs" onClick={() => onAction("stop", r)}>
                                Stop
                              </button>
                            )}
                            {r.status === "stopped" && (
                              <button className="btn btn-xs" onClick={() => onAction("resume", r)}>
                                Resume
                              </button>
                            )}
                            <button className="btn btn-xs" onClick={() => onAction("clone", r)}>
                              Clone…
                            </button>
                            <button className="btn btn-xs btn-ghost-danger" onClick={() => onAction("delete", r)}>
                              Delete
                            </button>
                          </div>
                        )}
                      </td>
                    )}
                    <td className="config-cell">
                      <div className="config-chips">
                        {varying.slice(0, 6).map((k) =>
                          k in fc ? (
                            <span key={k} className="kv" title={`${k}=${JSON.stringify(fc[k])}`}>
                              <span className="kv-k">{k}</span>=<span className="kv-v">{fmtValue(fc[k])}</span>
                            </span>
                          ) : null
                        )}
                        {varying.length > 6 && <span className="muted tiny">+{varying.length - 6} more</span>}
                        {varying.length === 0 && <span className="muted tiny">identical configs</span>}
                      </div>
                      {r.error && (
                        <div className="run-error" title={r.error}>
                          <span aria-hidden="true">✕</span> {r.error}
                        </div>
                      )}
                    </td>
                  </tr>
                  {isOpen && (
                    <tr className="lb-detail">
                      <td colSpan={7 + metrics.length + (live ? 1 : 0)}>
                        <div className="detail-grid">
                          <div>
                            <div className="detail-title">Config</div>
                            <pre className="code">{JSON.stringify(r.config, null, 2)}</pre>
                            <div className="muted tiny">hash {r.config_hash}</div>
                          </div>
                          <div>
                            <div className="detail-title">Estimates</div>
                            <table className="table mini">
                              <thead>
                                <tr>
                                  <th>metric</th>
                                  <th className="num">mean</th>
                                  <th className="num">lo</th>
                                  <th className="num">hi</th>
                                  <th className="num">n</th>
                                  <th className="num">last</th>
                                </tr>
                              </thead>
                              <tbody>
                                {Object.entries(r.estimates || {}).map(([m, e]) => (
                                  <tr key={m}>
                                    <td>{m}</td>
                                    <td className="num">{fmtMetric(m, e?.mean)}</td>
                                    <td className="num">{fmtMetric(m, e?.lo)}</td>
                                    <td className="num">{fmtMetric(m, e?.hi)}</td>
                                    <td className="num">{e?.n ?? "—"}</td>
                                    <td className="num">{fmtMetric(m, e?.last)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                            <div className="muted tiny">
                              {r.seconds != null && `compute ${r.seconds.toFixed(1)}s · `}spent {fmtUsd(r.cost_usd)}
                            </div>
                            {r.error && <pre className="code code-error">{r.error}</pre>}
                          </div>
                        </div>
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
        {rows.length === 0 && <div className="empty-inline muted">No runs with status “{statusFilter}”.</div>}
      </div>
    </div>
  );
}

function MetricCell({ metric, e, primary }) {
  const mean = e?.mean ?? null;
  const hasRange = !NO_RANGE_METRICS.has(metric) && e && (e.lo !== null || e.hi !== null) && e.lo !== undefined;
  return (
    <td className={"num metric-cell" + (primary ? " td-primary" : "")}>
      <div className="metric-mean">{fmtMetric(metric, mean)}</div>
      {hasRange && (
        <div className="metric-range">
          [{fmtMetric(metric, e.lo)}, {fmtMetric(metric, e.hi)}]
        </div>
      )}
    </td>
  );
}
