import { useMemo, useRef, useState } from "react";
import { useWidth } from "../hooks.js";
import { fmtMetric, fmtTick, meanOf, niceTicks } from "../util.js";

const H = 280;
const M = { l: 60, r: 18, t: 14, b: 38 };

/**
 * Scatter of runs on two metrics. Frontier (from POST /rank) is drawn in ink and connected;
 * other runs are grey. The hovered/pinned run takes its series colour (if it has one).
 */
export default function ParetoChart({ runs, metrics, x, y, setX, setY, front, colorMap, focusId, onHover, onPick }) {
  const [wrapRef, width] = useWidth(520);
  const [showTable, setShowTable] = useState(false);
  const lastHover = useRef(null);
  const [tipId, setTipId] = useState(null);

  const frontSet = useMemo(() => new Set(front), [front]);
  const pts = useMemo(() => {
    const out = [];
    for (const r of runs) {
      const vx = meanOf(r, x.metric);
      const vy = meanOf(r, y.metric);
      if (vx === null || vy === null) continue;
      out.push({ id: r.id, vx, vy, status: r.status, onFront: frontSet.has(r.id) });
    }
    return out;
  }, [runs, x.metric, y.metric, frontSet]);

  const W = Math.max(260, width);
  const iw = W - M.l - M.r;
  const ih = H - M.t - M.b;

  const controls = (
    <div className="pareto-controls">
      <AxisPicker label="Y" axis={y} setAxis={setY} metrics={metrics} />
      <AxisPicker label="X" axis={x} setAxis={setX} metrics={metrics} />
      <button className="btn btn-xs btn-plain table-toggle" onClick={() => setShowTable((v) => !v)}>
        {showTable ? "Chart" : "Table"}
      </button>
    </div>
  );

  if (!pts.length) {
    return (
      <div className="chart" ref={wrapRef}>
        {controls}
        <div className="chart-empty muted">No run has reported both metrics yet.</div>
      </div>
    );
  }

  const xs = niceTicks(Math.min(...pts.map((p) => p.vx)), Math.max(...pts.map((p) => p.vx)), 5);
  const ys = niceTicks(Math.min(...pts.map((p) => p.vy)), Math.max(...pts.map((p) => p.vy)), 5);
  const sx = (v) => M.l + ((v - xs.lo) / (xs.hi - xs.lo || 1)) * iw;
  const sy = (v) => M.t + ih - ((v - ys.lo) / (ys.hi - ys.lo || 1)) * ih;

  const frontPts = pts.filter((p) => p.onFront).sort((a, b) => a.vx - b.vx || a.vy - b.vy);
  const frontPath = frontPts.map((p, i) => `${i ? "L" : "M"}${sx(p.vx).toFixed(1)},${sy(p.vy).toFixed(1)}`).join("");
  const others = pts.filter((p) => !p.onFront);
  const focus = pts.find((p) => p.id === focusId);

  const setHover = (id) => {
    if (lastHover.current !== id) {
      lastHover.current = id;
      onHover(id);
      setTipId(id);
    }
  };
  const onMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const py = ((e.clientY - rect.top) / rect.height) * H;
    let best = null;
    let bestD = 24 * 24;
    for (const p of pts) {
      const dx = sx(p.vx) - px;
      const dy = sy(p.vy) - py;
      const d = dx * dx + dy * dy;
      if (d < bestD || (d === bestD && p.onFront)) {
        best = p.id;
        bestD = d;
      }
    }
    setHover(best);
  };
  const onLeave = () => setHover(null);

  // "better" corner
  const bx = x.dir === "max" ? W - M.r - 4 : M.l + 4;
  const by = y.dir === "max" ? M.t + 12 : M.t + ih - 6;
  const arrow = (y.dir === "max" ? "↑" : "↓") + (x.dir === "max" ? "→" : "←");

  const tipPt = tipId !== null ? pts.find((p) => p.id === tipId) : null;

  return (
    <div className="chart" ref={wrapRef}>
      {controls}
      {showTable ? (
        <div className="table-wrap chart-table">
          <table className="table mini">
            <thead>
              <tr>
                <th>run</th>
                <th className="num">{y.metric}</th>
                <th className="num">{x.metric}</th>
                <th>status</th>
              </tr>
            </thead>
            <tbody>
              {frontPts.map((p) => (
                <tr key={p.id}>
                  <td>
                    <span className="front-tag">◆</span> #{p.id}
                  </td>
                  <td className="num">{fmtMetric(y.metric, p.vy)}</td>
                  <td className="num">{fmtMetric(x.metric, p.vx)}</td>
                  <td>{p.status}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="muted tiny">Frontier runs only ({frontPts.length}); every run is in the leaderboard.</div>
        </div>
      ) : (
        <div className="chart-plot" style={{ height: H }}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            width={W}
            height={H}
            role="img"
            aria-label={`Pareto scatter of ${pts.length} runs: ${y.metric} versus ${x.metric}; ${frontPts.length} on the frontier`}
            onPointerMove={onMove}
            onPointerLeave={onLeave}
            onClick={() => lastHover.current !== null && onPick(lastHover.current)}
            className={tipId !== null ? "clickable" : ""}
          >
            {ys.ticks.map((t) => (
              <g key={`y${t}`}>
                <line className="grid" x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} />
                <text className="tick" x={M.l - 8} y={sy(t)} dy="0.32em" textAnchor="end">
                  {fmtTick(t)}
                </text>
              </g>
            ))}
            {xs.ticks.map((t) => (
              <text key={`x${t}`} className="tick" x={sx(t)} y={M.t + ih + 16} textAnchor="middle">
                {fmtTick(t)}
              </text>
            ))}
            <line className="axis" x1={M.l} x2={W - M.r} y1={M.t + ih} y2={M.t + ih} />
            <text className="axis-title" x={M.l + iw / 2} y={H - 4} textAnchor="middle">
              {x.metric} ({x.dir === "max" ? "higher" : "lower"} is better)
            </text>
            <text
              className="axis-title"
              transform={`translate(12 ${M.t + ih / 2}) rotate(-90)`}
              textAnchor="middle"
            >
              {y.metric} ({y.dir === "max" ? "higher" : "lower"} is better)
            </text>
            <text className="better-note" x={bx} y={by} textAnchor={x.dir === "max" ? "end" : "start"}>
              better {arrow}
            </text>

            <g className={"scatter-others" + (focus ? " dimmed" : "")}>
              {others.map((p) => (
                <circle key={p.id} cx={sx(p.vx)} cy={sy(p.vy)} r={4} />
              ))}
            </g>
            {frontPts.length > 1 && <path d={frontPath} className="front-line" />}
            <g className="scatter-front">
              {frontPts.map((p) => (
                <circle key={p.id} cx={sx(p.vx)} cy={sy(p.vy)} r={5} />
              ))}
            </g>
            {focus && (
              <g>
                <circle cx={sx(focus.vx)} cy={sy(focus.vy)} r={10} className="focus-halo" />
                <circle
                  cx={sx(focus.vx)}
                  cy={sy(focus.vy)}
                  r={6}
                  className="focus-dot"
                  style={{ fill: colorMap.get(focus.id) || "var(--ink)" }}
                />
              </g>
            )}
          </svg>
          {tipPt && (
            <div
              className="tooltip"
              style={{
                left: sx(tipPt.vx) > W * 0.6 ? undefined : sx(tipPt.vx) + 14,
                right: sx(tipPt.vx) > W * 0.6 ? W - sx(tipPt.vx) + 14 : undefined,
                top: Math.max(4, Math.min(H - 90, sy(tipPt.vy) - 30)),
              }}
            >
              <div className="tooltip-title">
                Run #{tipPt.id} {tipPt.onFront && <span className="front-tag">◆ frontier</span>}
              </div>
              <div className="tooltip-row">
                <strong>{fmtMetric(y.metric, tipPt.vy)}</strong>
                <span className="muted">{y.metric}</span>
              </div>
              <div className="tooltip-row">
                <strong>{fmtMetric(x.metric, tipPt.vx)}</strong>
                <span className="muted">{x.metric}</span>
              </div>
              <div className="muted tiny">{tipPt.status} · click to pin</div>
            </div>
          )}
        </div>
      )}
      <div className="chart-legend small">
        <span className="legend-item static">
          <span className="dot-key" style={{ background: "var(--ink)" }} />
          frontier (not dominated on both axes) · {frontPts.length}
        </span>
        <span className="legend-item static">
          <span className="dot-key" style={{ background: "var(--deemph)" }} />
          dominated · {others.length}
        </span>
      </div>
    </div>
  );
}

function AxisPicker({ label, axis, setAxis, metrics }) {
  return (
    <span className="axis-picker">
      <span className="muted small">{label}</span>
      <select
        aria-label={`${label} axis metric`}
        value={axis.metric || ""}
        onChange={(e) => setAxis({ ...axis, metric: e.target.value })}
      >
        {metrics.map((m) => (
          <option key={m} value={m}>
            {m}
          </option>
        ))}
      </select>
      <button
        className="dir-toggle"
        onClick={() => setAxis({ ...axis, dir: axis.dir === "max" ? "min" : "max" })}
        title="Toggle whether higher or lower is better"
      >
        {axis.dir === "max" ? "max ↑" : "min ↓"}
      </button>
    </span>
  );
}
