import { timeAgo } from "../util.js";
import { StatusPill } from "./Bits.jsx";

export default function Sidebar({ experiments, loading, error, selectedId, onSelect }) {
  const sorted = [...experiments].sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
  return (
    <aside className="sidebar">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true">◆</span>
        <span className="brand-name">Tunely</span>
        {error && experiments.length > 0 && (
          <span className="conn-warn" title={`Last refresh failed: ${error.message}`}>offline</span>
        )}
      </div>
      <div className="sidebar-title">Experiments</div>
      {loading && !experiments.length && <div className="sidebar-empty muted">Loading…</div>}
      {!loading && !experiments.length && !error && (
        <div className="sidebar-empty muted">
          None yet. Run <code>tunely demo</code>.
        </div>
      )}
      <ul className="exp-list">
        {sorted.map((e) => (
          <li key={e.id}>
            <button
              className={"exp-item" + (e.id === selectedId ? " selected" : "")}
              onClick={() => onSelect(e.id)}
              aria-current={e.id === selectedId ? "true" : undefined}
            >
              <div className="exp-item-top">
                <span className="exp-name" title={e.name}>
                  {e.name}
                </span>
                <span className="exp-id">#{e.id}</span>
              </div>
              <div className="exp-item-bottom">
                <StatusPill status={e.status} live={e.live} small />
                <span className="muted small">
                  {e.kind} · {e.run_count} run{e.run_count === 1 ? "" : "s"}
                </span>
              </div>
              <div className="muted tiny">{timeAgo(e.created_at)}</div>
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
