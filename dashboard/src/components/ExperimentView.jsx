import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, runOp } from "../api.js";
import { usePoll } from "../hooks.js";
import { directionFor, meanOf } from "../util.js";
import Header from "./Header.jsx";
import Leaderboard from "./Leaderboard.jsx";
import RankBar from "./RankBar.jsx";
import LiveChart from "./LiveChart.jsx";
import ParetoChart from "./ParetoChart.jsx";
import AuditLog from "./AuditLog.jsx";
import SharedWork from "./SharedWork.jsx";
import CloneModal from "./CloneModal.jsx";
import { Tabs } from "./Bits.jsx";

const MAX_SLOTS = 8;

export default function ExperimentView({ summary, notify, confirm }) {
  const id = summary.id;
  const live = !!summary.live;
  // While live, poll every 2s; otherwise refetch only when the summary changes.
  const staticKey = `${id}:${summary.status}:${summary.updated_at ?? ""}:${summary.ended_at ?? ""}:${summary.run_count}`;
  const pollKey = live ? `${id}:live` : staticKey;
  const interval = live ? 2000 : null;

  const detail = usePoll(() => api.experiment(id), { key: pollKey, resetKey: id, interval });
  const history = usePoll(() => api.history(id), { key: pollKey, resetKey: id, interval });
  const audit = usePoll(() => api.audit(id), { key: pollKey, resetKey: id, interval });
  const shared = usePoll(() => api.sharedWork(id), { key: pollKey, resetKey: id, interval: live ? 4000 : null });

  const exp = detail.data?.experiment || summary;
  const runs = useMemo(() => detail.data?.runs || [], [detail.data]);
  const metrics = useMemo(() => detail.data?.metrics || [], [detail.data]);
  const expGoals = useMemo(
    () => (exp.goals || []).map((g) => ({ metric: g.metric, direction: g.direction || "max" })),
    [exp.goals]
  );

  // ---- primary metric
  const [primaryState, setPrimaryState] = useState(null);
  const defaultPrimary =
    expGoals.find((g) => metrics.includes(g.metric))?.metric ||
    metrics.find((m) => m !== "cost_per_sample" && m !== "seconds_per_sample") ||
    metrics[0] ||
    null;
  const primary = primaryState && metrics.includes(primaryState) ? primaryState : defaultPrimary;

  // ---- ranking goals ("rank by"); null = the experiment's own goals
  const [rankGoalsState, setRankGoals] = useState(null);
  const defaultRankGoals = useMemo(
    () => expGoals.filter((g) => !metrics.length || metrics.includes(g.metric)),
    [expGoals, metrics]
  );
  const rankGoals = rankGoalsState ?? defaultRankGoals;
  const dirOf = useCallback((m) => directionFor(m, rankGoals, expGoals), [rankGoals, expGoals]);
  const primaryDir = primary ? dirOf(primary) : "max";

  // ---- pareto axes: y = primary metric (max), x = cost_usd (min) by default
  const [paretoX, setParetoX] = useState(null);
  const [paretoY, setParetoY] = useState(null);
  const px =
    paretoX && metrics.includes(paretoX.metric)
      ? paretoX
      : { metric: metrics.includes("cost_per_sample") ? "cost_per_sample" : metrics[1] || primary, dir: "min" };
  const py = paretoY && metrics.includes(paretoY.metric) ? paretoY : { metric: primary, dir: primaryDir };

  const rankBody = useMemo(() => {
    const pareto = {};
    if (px.metric) pareto[px.metric] = px.dir;
    if (py.metric) pareto[py.metric] = py.dir;
    return {
      goals: rankGoals.map((g) => ({ metric: g.metric, direction: g.direction })),
      pareto,
      include_stopped: true,
    };
  }, [rankGoals, px.metric, px.dir, py.metric, py.dir]);
  const rankKey = metrics.length ? `${pollKey}|${JSON.stringify(rankBody)}` : null;
  const rank = usePoll(() => api.rank(id, rankBody), { key: rankKey, resetKey: id, interval });
  const ranking = rank.data?.ranking || [];
  const front = rank.data?.front || [];

  // ---- leaderboard sort
  const [sort, setSort] = useState({ key: "rank", dir: "asc" });
  const choosePrimary = (m) => {
    setPrimaryState(m);
    setSort({ key: m, dir: dirOf(m) === "max" ? "desc" : "asc" });
  };

  // ---- highlight top-N by the primary metric; colours stick to runs (never repainted by rank)
  const [topN, setTopN] = useState(8);
  const highlightIds = useMemo(() => {
    if (!primary) return [];
    const scored = runs.filter((r) => meanOf(r, primary) !== null);
    scored.sort((a, b) => {
      const d = meanOf(a, primary) - meanOf(b, primary);
      return primaryDir === "max" ? -d : d;
    });
    return scored.slice(0, Math.min(topN, MAX_SLOTS)).map((r) => r.id);
  }, [runs, primary, primaryDir, topN]);

  const slotRef = useRef(new Map());
  const colorMap = useMemo(() => {
    const m = slotRef.current;
    const keep = new Set(highlightIds);
    for (const rid of [...m.keys()]) if (!keep.has(rid)) m.delete(rid);
    const used = new Set(m.values());
    for (const rid of highlightIds) {
      if (m.has(rid)) continue;
      let s = 0;
      while (used.has(s)) s++;
      m.set(rid, s);
      used.add(s);
    }
    const out = new Map();
    for (const rid of highlightIds) out.set(rid, `var(--series-${m.get(rid) + 1})`);
    return out;
  }, [highlightIds]);

  // ---- hover / pin (shared between table, chart, scatter, audit)
  const [hoverId, setHoverId] = useState(null);
  const [pinnedId, setPinnedId] = useState(null);
  const focusId = hoverId ?? pinnedId;
  const [statusFilter, setStatusFilter] = useState("all");

  const pinRun = useCallback((rid) => {
    if (rid === null || rid === undefined) return;
    setPinnedId((cur) => (cur === rid ? null : rid));
    setStatusFilter("all");
    setTimeout(
      () => document.getElementById(`run-row-${rid}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" }),
      50
    );
  }, []);
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && setPinnedId(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // ---- IC Ops
  const [pending, setPending] = useState({});
  const [cloneOf, setCloneOf] = useState(null);
  const doOp = async (body, label) => {
    const k = body.run_id ?? "exp";
    setPending((p) => ({ ...p, [k]: body.op }));
    try {
      const op = await runOp(id, body);
      const kind = op.status === "applied" ? "applied" : op.status === "rejected" ? "rejected" : "info";
      let text = op.message || op.status;
      if (op.result_run_id && !String(text).includes(`#${op.result_run_id}`)) text += ` (new run #${op.result_run_id})`;
      notify(kind, text, `${label} — ${op.status}`);
      if (op.result_run_id) pinRun(op.result_run_id);
    } catch (e) {
      notify("error", e.message, `${label} failed`);
    } finally {
      setPending((p) => {
        const n = { ...p };
        delete n[k];
        return n;
      });
      detail.refresh();
      audit.refresh();
      history.refresh();
    }
  };

  const onRunAction = async (action, run) => {
    if (action === "stop") return doOp({ op: "stop", run_id: run.id }, `Stop run #${run.id}`);
    if (action === "resume") return doOp({ op: "resume", run_id: run.id }, `Resume run #${run.id}`);
    if (action === "clone") return setCloneOf(run);
    if (action === "delete") {
      const ok = await confirm({
        title: `Delete run #${run.id}?`,
        message: "The run is cancelled and removed from the leaderboard and rankings. This can’t be undone.",
        confirmLabel: "Delete run",
        danger: true,
      });
      if (ok) doOp({ op: "delete", run_id: run.id }, `Delete run #${run.id}`);
    }
    return undefined;
  };
  const stopExperiment = async () => {
    const ok = await confirm({
      title: "Stop the whole experiment?",
      message:
        "The engine stops every run and ends the experiment. Results so far are kept and can still be ranked and compared here.",
      confirmLabel: "Stop experiment",
      danger: true,
    });
    if (ok) doOp({ op: "stop_experiment" }, "Stop experiment");
  };

  const [tab, setTab] = useState("audit");
  const numChunks = exp.num_chunks || 1;
  const firstLoad = !detail.data && !detail.error;

  if (detail.error && !detail.data) {
    return (
      <div className="empty-state">
        <h2>Couldn’t load experiment #{id}</h2>
        <p className="muted">{detail.error.message}</p>
      </div>
    );
  }

  return (
    <div className="exp-view">
      <Header
        exp={exp}
        counts={detail.data?.counts}
        live={live}
        onStop={stopExperiment}
        stopping={!!pending.exp}
      />

      {firstLoad ? (
        <div className="empty-state muted">Loading experiment…</div>
      ) : runs.length === 0 ? (
        <div className="empty-state">
          <h2>No runs yet</h2>
          <p className="muted">Runs appear as soon as the engine registers its configs.</p>
        </div>
      ) : (
        <>
          <div className="filter-row">
            <label className="field">
              <span>Primary metric</span>
              <select value={primary || ""} onChange={(e) => choosePrimary(e.target.value)}>
                {metrics.map((m) => (
                  <option key={m} value={m}>
                    {m} ({dirOf(m)})
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Highlight top</span>
              <select value={topN} onChange={(e) => setTopN(+e.target.value)}>
                {[1, 3, 5, 8].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
            <span className="muted small filter-hint">
              Hover a line, dot or row to highlight that run everywhere. Click to pin (Esc clears).
            </span>
            {pinnedId !== null && (
              <button className="chip chip-active" onClick={() => setPinnedId(null)} title="Unpin (Esc)">
                pinned #{pinnedId} ×
              </button>
            )}
          </div>

          <div className="grid-2">
            <section className="card">
              <div className="card-head">
                <h3>
                  Running estimate of <code>{primary}</code> per chunk
                </h3>
                <span className="muted small">
                  {primaryDir === "max" ? "higher is better" : "lower is better"}
                </span>
              </div>
              <LiveChart
                runs={runs}
                history={history.data}
                metric={primary}
                direction={primaryDir}
                numChunks={numChunks}
                highlightIds={highlightIds}
                colorMap={colorMap}
                focusId={focusId}
                onHover={setHoverId}
                onPick={pinRun}
              />
            </section>
            <section className="card">
              <div className="card-head">
                <h3>Pareto view</h3>
                <span className="muted small">
                  {front.length} run{front.length === 1 ? "" : "s"} on the frontier
                </span>
              </div>
              <ParetoChart
                runs={runs}
                metrics={metrics}
                x={px}
                y={py}
                setX={setParetoX}
                setY={setParetoY}
                front={front}
                colorMap={colorMap}
                focusId={focusId}
                onHover={setHoverId}
                onPick={pinRun}
              />
            </section>
          </div>

          <section className="card">
            <div className="card-head">
              <h3>Leaderboard</h3>
              <span className="muted small">
                {live ? "IC Ops enabled — the engine is live" : "read-only — the experiment is not live"}
              </span>
            </div>
            <RankBar
              metrics={metrics}
              goals={rankGoals}
              defaultGoals={defaultRankGoals}
              setGoals={setRankGoals}
              ranking={ranking}
              runs={runs}
              active={sort.key === "rank"}
              onSortByRank={() => setSort({ key: "rank", dir: "asc" })}
              error={rank.error}
            />
            <Leaderboard
              runs={runs}
              metrics={metrics}
              numChunks={numChunks}
              primary={primary}
              dirOf={dirOf}
              sort={sort}
              setSort={setSort}
              ranking={ranking}
              front={front}
              colorMap={colorMap}
              focusId={focusId}
              pinnedId={pinnedId}
              onHover={setHoverId}
              onPick={pinRun}
              live={live}
              pending={pending}
              onAction={onRunAction}
              statusFilter={statusFilter}
              setStatusFilter={setStatusFilter}
            />
          </section>
        </>
      )}

      <section className="card">
        <Tabs
          tabs={[
            { id: "audit", label: "Audit log", count: audit.data?.length },
            { id: "shared", label: "Shared work", count: shared.data?.rows?.length },
          ]}
          active={tab}
          onChange={setTab}
        />
        {tab === "audit" ? (
          <AuditLog
            entries={audit.data}
            error={audit.error}
            onPick={pinRun}
            pinnedId={pinnedId}
            onHover={setHoverId}
          />
        ) : (
          <SharedWork data={shared.data} error={shared.error} />
        )}
      </section>

      {cloneOf && (
        <CloneModal
          run={cloneOf}
          onClose={() => setCloneOf(null)}
          onSubmit={(overrides, warm) => {
            const r = cloneOf;
            setCloneOf(null);
            doOp({ op: "clone", run_id: r.id, overrides, warm_start: warm }, `Clone run #${r.id}`);
          }}
        />
      )}
    </div>
  );
}
