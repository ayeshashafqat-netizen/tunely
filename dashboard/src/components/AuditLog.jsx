import { useMemo, useState } from "react";
import { fmtTime, fmtDateTime } from "../util.js";

const ACTORS = ["all", "agent", "user", "system"];

export default function AuditLog({ entries, error, onPick, pinnedId, onHover }) {
  const [actor, setActor] = useState("all");
  const list = entries || [];
  const counts = useMemo(() => {
    const c = { all: list.length };
    for (const e of list) c[e.actor] = (c[e.actor] || 0) + 1;
    return c;
  }, [list]);
  const shown = useMemo(
    () =>
      [...(actor === "all" ? list : list.filter((e) => e.actor === actor))].sort(
        (a, b) => (b.created_at || 0) - (a.created_at || 0) || b.id - a.id
      ),
    [list, actor]
  );

  if (!entries && !error) return <div className="empty-inline muted">Loading audit log…</div>;

  return (
    <div className="audit">
      <div className="lb-toolbar">
        <div className="chips" role="group" aria-label="Filter by actor">
          {ACTORS.map((a) => (
            <button
              key={a}
              className={"chip" + (actor === a ? " chip-active" : "")}
              onClick={() => setActor(a)}
              disabled={a !== "all" && !counts[a]}
            >
              {a !== "all" && <span className={`actor-dot actor-${a}`} aria-hidden="true" />}
              {a} <span className="chip-count">{counts[a] || 0}</span>
            </button>
          ))}
        </div>
        <span className="muted small">Newest first. Every automatic action is logged with its reason before it is applied.</span>
      </div>
      {error && <div className="banner banner-critical">Couldn’t load the audit log: {error.message}</div>}
      {shown.length === 0 ? (
        <div className="empty-inline muted">No entries{actor !== "all" ? ` from ${actor}` : ""} yet.</div>
      ) : (
        <div className="table-wrap audit-wrap">
          <table className="table audit-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Actor</th>
                <th>Action</th>
                <th>Run</th>
                <th>Reason</th>
                <th>Outcome</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((e) => {
                const d = e.details || {};
                const outcome = d.outcome;
                const rejected = typeof outcome === "string" && outcome.startsWith("rejected");
                return (
                  <tr
                    key={e.id}
                    className={pinnedId !== null && pinnedId === e.run_id ? "row-pinned" : ""}
                    onMouseEnter={() => e.run_id != null && onHover(e.run_id)}
                    onMouseLeave={() => e.run_id != null && onHover(null)}
                  >
                    <td className="nowrap" title={fmtDateTime(e.created_at)}>
                      {fmtTime(e.created_at)}
                    </td>
                    <td>
                      <span className={`actor actor-${e.actor}`}>{e.actor}</span>
                    </td>
                    <td className="nowrap">
                      <code>{e.action}</code>
                    </td>
                    <td className="nowrap">
                      {e.run_id != null ? (
                        <button className="link" onClick={() => onPick(e.run_id)} title="Highlight this run">
                          #{e.run_id}
                        </button>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </td>
                    <td className="reason">{e.reason}</td>
                    <td className="outcome">
                      {outcome ? (
                        <span className={rejected ? "tone-text-critical" : ""}>
                          {rejected ? "✕ " : "✓ "}
                          {outcome}
                        </span>
                      ) : (
                        <span className="muted">—</span>
                      )}
                      {d.new_run_id != null && (
                        <>
                          {" "}
                          <button className="link" onClick={() => onPick(d.new_run_id)}>
                            → #{d.new_run_id}
                          </button>
                        </>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
