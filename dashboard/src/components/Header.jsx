import { fmtDateTime, fmtDuration, fmtUsd } from "../util.js";
import { Meter, StatusPill } from "./Bits.jsx";

const RUN_STATUS_ORDER = ["active", "completed", "stopped", "failed"];

export default function Header({ exp, counts, live, onStop, stopping }) {
  const budget = exp.budget || {};
  const maxSeconds = budget.max_minutes !== null && budget.max_minutes !== undefined ? budget.max_minutes * 60 : null;
  const countEntries = Object.entries(counts || {}).sort(
    (a, b) => idx(a[0]) - idx(b[0])
  );
  const showMessage = exp.message && exp.status !== "running";

  return (
    <header className="exp-header card">
      <div className="exp-header-top">
        <div className="exp-title">
          <h1>
            {exp.name} <span className="muted exp-title-id">#{exp.id}</span>
          </h1>
          <div className="exp-sub">
            <StatusPill status={exp.status} live={live} />
            <span className="muted small">
              {exp.kind} · {exp.num_chunks} chunks · population {exp.population ?? "—"} · started{" "}
              {fmtDateTime(exp.started_at || exp.created_at)}
            </span>
          </div>
        </div>
        {live && (
          <button className="btn danger" onClick={onStop} disabled={stopping}>
            {stopping ? "Stopping…" : "Stop experiment"}
          </button>
        )}
      </div>

      {exp.status_note && (
        <div className="banner banner-warning" role="alert">
          <span aria-hidden="true">▲</span> {exp.status_note}
        </div>
      )}
      {showMessage && <div className="exp-message muted small">{exp.message}</div>}

      <div className="exp-header-stats">
        <Meter
          label="Spend"
          value={exp.spent_usd || 0}
          max={budget.max_cost_usd}
          format={fmtUsd}
        />
        <Meter label="Time" value={exp.elapsed_s || 0} max={maxSeconds} format={fmtDuration} />
        {budget.max_cost_usd == null && (
          <div className="stat-inline">
            <span className="muted small">Spend</span> <strong>{fmtUsd(exp.spent_usd || 0)}</strong>
          </div>
        )}
        {maxSeconds == null && (
          <div className="stat-inline">
            <span className="muted small">Elapsed</span> <strong>{fmtDuration(exp.elapsed_s || 0)}</strong>
          </div>
        )}
        <div className="run-counts" aria-label="Runs by status">
          {countEntries.map(([status, n]) => (
            <span key={status} className="count-chip">
              <StatusPill status={status} small /> <strong>{n}</strong>
            </span>
          ))}
        </div>
      </div>
    </header>
  );
}

function idx(s) {
  const i = RUN_STATUS_ORDER.indexOf(s);
  return i === -1 ? 99 : i;
}
