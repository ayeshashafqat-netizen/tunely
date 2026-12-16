import { fmtDuration } from "../util.js";

export default function SharedWork({ data, error }) {
  if (error) return <div className="banner banner-critical">Couldn’t load shared work: {error.message}</div>;
  if (!data) return <div className="empty-inline muted">Loading shared work…</div>;
  const rows = [...(data.rows || [])].sort((a, b) => b.hits - a.hits || a.stage.localeCompare(b.stage));
  const total = data.builds + data.reuses;
  return (
    <div className="shared">
      <p className="muted small">
        Expensive stages (indexes, embeddings, base-model loads…) are built once and reused by every run that needs the
        same inputs.
      </p>
      <div className="stat-tiles">
        <Tile label="Builds" value={data.builds.toLocaleString()} />
        <Tile
          label="Reuses"
          value={data.reuses.toLocaleString()}
          sub={total ? `${Math.round((data.reuses / total) * 100)}% of lookups served from cache` : null}
        />
        <Tile
          label="Duplicate builds"
          value={data.duplicate_builds.toLocaleString()}
          sub={data.duplicate_builds ? "same artifact built more than once" : "none — every artifact built once"}
        />
        <Tile label="Time spent building" value={fmtDuration(data.seconds_built)} />
      </div>
      {rows.length === 0 ? (
        <div className="empty-inline muted">No shared stages recorded for this experiment.</div>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Key</th>
                <th>Description</th>
                <th className="num">Builds</th>
                <th className="num">Hits</th>
                <th className="num">Build time</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={`${r.stage}:${r.key}`}>
                  <td>
                    <code>{r.stage}</code>
                  </td>
                  <td>
                    <code className="muted">{r.key}</code>
                  </td>
                  <td className="reason">
                    <code>{r.description}</code>
                  </td>
                  <td className={"num" + (r.builds > 1 ? " tone-text-warning" : "")}>
                    {r.builds > 1 && <span aria-label="duplicate">▲ </span>}
                    {r.builds}
                  </td>
                  <td className="num">{r.hits}</td>
                  <td className="num">{fmtDuration(r.seconds)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function Tile({ label, value, sub }) {
  return (
    <div className="tile">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
      {sub && <div className="tile-sub muted tiny">{sub}</div>}
    </div>
  );
}
