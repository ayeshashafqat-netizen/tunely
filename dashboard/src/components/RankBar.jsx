import { directionFor, fmtMetric, meanOf } from "../util.js";

/**
 * "Rank by" control: an ordered list of goals sent to POST /rank.
 * Re-ranking only reads stored estimates — nothing is re-run.
 */
export default function RankBar({ metrics, goals, defaultGoals, setGoals, ranking, runs, active, onSortByRank, error }) {
  const update = (i, patch) => setGoals(goals.map((g, j) => (j === i ? { ...g, ...patch } : g)));
  const move = (i, d) => {
    const n = [...goals];
    const j = i + d;
    if (j < 0 || j >= n.length) return;
    [n[i], n[j]] = [n[j], n[i]];
    setGoals(n);
  };
  const remove = (i) => setGoals(goals.filter((_, j) => j !== i));
  const unused = metrics.filter((m) => !goals.some((g) => g.metric === m));
  const add = () => {
    if (!unused.length) return;
    const m = unused[0];
    setGoals([...goals, { metric: m, direction: directionFor(m) }]);
  };
  const isDefault = JSON.stringify(goals) === JSON.stringify(defaultGoals);

  const winnerId = ranking[0];
  const winner = runs.find((r) => r.id === winnerId);

  return (
    <div className="rankbar">
      <div className="rankbar-row">
        <span className="rankbar-label">Rank by</span>
        <ol className="goal-list">
          {goals.map((g, i) => (
            <li key={`${g.metric}-${i}`} className="goal">
              <span className="goal-n">{i + 1}</span>
              <select
                aria-label={`Goal ${i + 1} metric`}
                value={g.metric}
                onChange={(e) => update(i, { metric: e.target.value })}
              >
                {(metrics.includes(g.metric) ? metrics : [g.metric, ...metrics])
                  .filter((m) => m === g.metric || !goals.some((x) => x.metric === m))
                  .map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
              </select>
              <button
                className="dir-toggle"
                onClick={() => update(i, { direction: g.direction === "max" ? "min" : "max" })}
                title="Toggle direction"
              >
                {g.direction === "max" ? "max ↑" : "min ↓"}
              </button>
              <span className="goal-tools">
                <button className="icon-btn" disabled={i === 0} onClick={() => move(i, -1)} aria-label="Move up">
                  ←
                </button>
                <button
                  className="icon-btn"
                  disabled={i === goals.length - 1}
                  onClick={() => move(i, 1)}
                  aria-label="Move down"
                >
                  →
                </button>
                <button className="icon-btn" onClick={() => remove(i)} aria-label="Remove goal">
                  ×
                </button>
              </span>
            </li>
          ))}
        </ol>
        {unused.length > 0 && (
          <button className="btn btn-xs" onClick={add}>
            + goal
          </button>
        )}
        {!isDefault && (
          <button className="btn btn-xs btn-plain" onClick={() => setGoals(null)}>
            reset to experiment goals
          </button>
        )}
        {!active && (
          <button className="btn btn-xs primary" onClick={onSortByRank}>
            Sort leaderboard by this ranking
          </button>
        )}
      </div>
      <div className="rankbar-row muted small">
        <span>
          <strong>Re-pick a winner without re-running:</strong> ranking is recomputed from the estimates already stored for
          every run (goal 1 first, later goals break ties). Nothing is re-evaluated and no budget is spent.
        </span>
        {winner && (
          <span className="winner">
            Winner: <strong>#{winner.id}</strong>
            {goals.slice(0, 2).map((g) => (
              <span key={g.metric}>
                {" "}
                · {g.metric} {fmtMetric(g.metric, meanOf(winner, g.metric))}
              </span>
            ))}
          </span>
        )}
        {error && <span className="tone-text-critical">ranking failed: {error.message}</span>}
      </div>
    </div>
  );
}
