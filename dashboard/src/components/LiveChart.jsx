import { useMemo, useRef, useState } from "react";
import { useWidth } from "../hooks.js";
import { NO_RANGE_METRICS, fmtMetric, fmtTick, niceTicks } from "../util.js";

const H = 280;
const M = { l: 56, r: 18, t: 12, b: 36 };

/**
 * Running estimate per chunk for every run. Top-N runs (by the primary metric)
 * carry their own colour plus a 95% band; every other run is a grey context line.
 */
export default function LiveChart({
  runs,
  history,
  metric,
  direction,
  numChunks,
  highlightIds,
  colorMap,
  focusId,
  onHover,
  onPick,
}) {
  const [wrapRef, width] = useWidth(640);
  const [hoverX, setHoverX] = useState(null);
  const [showTable, setShowTable] = useState(false);
  const lastHover = useRef(null);
  const showRange = metric && !NO_RANGE_METRICS.has(metric);

  const runStatus = useMemo(() => new Map(runs.map((r) => [r.id, r.status])), [runs]);

  const series = useMemo(() => {
    if (!history || !metric) return [];
    const out = [];
    for (const [k, pts] of Object.entries(history)) {
      const id = Number(k);
      if (!runStatus.has(id)) continue;
      const p = [];
      for (const h of pts || []) {
        const e = h.estimates?.[metric];
        if (!e || e.mean === null || e.mean === undefined) continue;
        p.push({ x: h.chunk + 1, y: e.mean, lo: e.lo ?? null, hi: e.hi ?? null });
      }
      p.sort((a, b) => a.x - b.x);
      if (p.length) out.push({ id, pts: p });
    }
    return out;
  }, [history, metric, runStatus]);

  const byId = useMemo(() => new Map(series.map((s) => [s.id, s])), [series]);
  const hlSet = useMemo(() => new Set(highlightIds), [highlightIds]);

  const W = Math.max(280, width);
  const iw = W - M.l - M.r;
  const ih = H - M.t - M.b;

  const maxX = Math.max(numChunks || 1, ...series.map((s) => s.pts[s.pts.length - 1].x), 1);
  const maxDataX = Math.max(1, ...series.map((s) => s.pts[s.pts.length - 1].x));
  const sx = (x) => (maxX <= 1 ? M.l + iw / 2 : M.l + ((x - 1) / (maxX - 1)) * iw);

  const yDomain = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const s of series) {
      const banded = showRange && (hlSet.has(s.id) || s.id === focusId);
      for (const p of s.pts) {
        lo = Math.min(lo, p.y);
        hi = Math.max(hi, p.y);
        if (banded) {
          if (p.lo !== null) lo = Math.min(lo, p.lo);
          if (p.hi !== null) hi = Math.max(hi, p.hi);
        }
      }
    }
    if (!Number.isFinite(lo)) return null;
    return niceTicks(lo, hi, 5);
  }, [series, showRange, hlSet, focusId]);

  const emptyMsg = !metric
    ? "No metrics reported yet."
    : !history
      ? "Loading history…"
      : !series.length || !yDomain
        ? "Waiting for the first chunk to finish…"
        : null;
  if (emptyMsg)
    return (
      <div className="chart" ref={wrapRef}>
        <div className="chart-empty muted">{emptyMsg}</div>
      </div>
    );

  const sy = (y) => M.t + ih - ((y - yDomain.lo) / (yDomain.hi - yDomain.lo || 1)) * ih;
  const path = (pts) => pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
  const band = (pts) => {
    const q = pts.filter((p) => p.lo !== null && p.hi !== null);
    if (q.length < 2) return null;
    const top = q.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.hi).toFixed(1)}`).join("");
    const bot = [...q]
      .reverse()
      .map((p) => `L${sx(p.x).toFixed(1)},${sy(p.lo).toFixed(1)}`)
      .join("");
    return top + bot + "Z";
  };

  const focusSeries = focusId !== null && focusId !== undefined ? byId.get(focusId) : null;
  const dimming = !!focusSeries;
  const others = series.filter((s) => !hlSet.has(s.id) && s.id !== focusId);
  const highlighted = highlightIds.map((id) => byId.get(id)).filter(Boolean);
  const xTicks = Array.from({ length: maxX }, (_, i) => i + 1).filter(
    (x) => maxX <= 12 || x === 1 || x === maxX || x % Math.ceil(maxX / 10) === 0
  );

  const setHover = (id) => {
    if (lastHover.current !== id) {
      lastHover.current = id;
      onHover(id);
    }
  };

  const onMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const py = ((e.clientY - rect.top) / rect.height) * H;
    const x = maxX <= 1 ? 1 : Math.round(1 + ((px - M.l) / iw) * (maxX - 1));
    const cx = Math.min(maxDataX, Math.max(1, x));
    setHoverX(cx);
    let best = null;
    let bestD = 14;
    for (const s of series) {
      const p = s.pts.find((q) => q.x === cx);
      if (!p) continue;
      const d = Math.abs(sy(p.y) - py);
      if (d < bestD || (d === bestD && hlSet.has(s.id))) {
        best = s.id;
        bestD = d;
      }
    }
    setHover(best);
  };
  const onLeave = () => {
    setHoverX(null);
    setHover(null);
  };
  const onKey = (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const d = e.key === "ArrowRight" ? 1 : -1;
      setHoverX((x) => Math.min(maxDataX, Math.max(1, (x ?? (d > 0 ? 0 : maxDataX + 1)) + d)));
    }
  };

  // tooltip rows: focused run first, then highlighted runs ordered by value at this chunk
  let tip = null;
  if (hoverX !== null) {
    const ids = [...highlightIds];
    if (focusId !== null && focusId !== undefined && !hlSet.has(focusId)) ids.unshift(focusId);
    const rows = ids
      .map((id) => {
        const p = byId.get(id)?.pts.find((q) => q.x === hoverX);
        return p ? { id, p } : null;
      })
      .filter(Boolean);
    rows.sort((a, b) => {
      if (a.id === focusId) return -1;
      if (b.id === focusId) return 1;
      return direction === "max" ? b.p.y - a.p.y : a.p.y - b.p.y;
    });
    const left = sx(hoverX);
    tip = { left, rows, flip: left > W * 0.6 };
  }

  return (
    <div className="chart" ref={wrapRef}>
      <div className="chart-legend" aria-label="Legend">
        {highlighted.map((s) => (
          <button
            key={s.id}
            className={"legend-item" + (focusId === s.id ? " active" : "")}
            onMouseEnter={() => onHover(s.id)}
            onMouseLeave={() => onHover(null)}
            onClick={() => onPick(s.id)}
          >
            <span className="line-key" style={{ background: colorMap.get(s.id) }} />#{s.id}
          </button>
        ))}
        {others.length > 0 && (
          <span className="legend-item static">
            <span className="line-key" style={{ background: "var(--deemph)" }} />
            {others.length} other run{others.length === 1 ? "" : "s"}
          </span>
        )}
        <button className="btn btn-xs btn-plain table-toggle" onClick={() => setShowTable((v) => !v)}>
          {showTable ? "Chart" : "Table"}
        </button>
      </div>

      {showTable ? (
        <HistoryTable
          series={[...(focusSeries && !hlSet.has(focusId) ? [focusSeries] : []), ...highlighted]}
          maxX={maxX}
          metric={metric}
          colorMap={colorMap}
        />
      ) : (
        <div className="chart-plot" style={{ height: H }}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            width={W}
            height={H}
            role="img"
            aria-label={`Running estimate of ${metric} per chunk for ${series.length} runs`}
            tabIndex={0}
            onPointerMove={onMove}
            onPointerLeave={onLeave}
            onBlur={onLeave}
            onKeyDown={onKey}
            onClick={() => lastHover.current !== null && onPick(lastHover.current)}
            className={lastHover.current !== null ? "clickable" : ""}
          >
            {/* grid + axes */}
            {yDomain.ticks.map((t) => (
              <g key={t}>
                <line className="grid" x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} />
                <text className="tick" x={M.l - 8} y={sy(t)} dy="0.32em" textAnchor="end">
                  {fmtTick(t)}
                </text>
              </g>
            ))}
            <line className="axis" x1={M.l} x2={W - M.r} y1={M.t + ih} y2={M.t + ih} />
            {xTicks.map((x) => (
              <text key={x} className="tick" x={sx(x)} y={M.t + ih + 16} textAnchor="middle">
                {x}
              </text>
            ))}
            <text className="axis-title" x={M.l + iw / 2} y={H - 4} textAnchor="middle">
              chunk
            </text>

            {/* context runs */}
            <g className={"ctx-lines" + (dimming ? " dimmed" : "")}>
              {others.map((s) =>
                s.pts.length > 1 ? (
                  <path key={s.id} d={path(s.pts)} />
                ) : (
                  <circle key={s.id} cx={sx(s.pts[0].x)} cy={sy(s.pts[0].y)} r={2.5} />
                )
              )}
            </g>

            {/* bands for highlighted runs */}
            {showRange &&
              highlighted.map((s) => {
                const d = band(s.pts);
                return d ? (
                  <path
                    key={`b${s.id}`}
                    d={d}
                    className="band"
                    style={{ fill: colorMap.get(s.id), opacity: dimming && focusId !== s.id ? 0.03 : 0.08 }}
                  />
                ) : null;
              })}

            {/* highlighted lines */}
            {highlighted.map((s) => {
              const c = colorMap.get(s.id);
              const last = s.pts[s.pts.length - 1];
              const op = dimming && focusId !== s.id ? 0.3 : 1;
              return (
                <g key={`l${s.id}`} style={{ opacity: op }}>
                  {s.pts.length > 1 && <path d={path(s.pts)} className="series-line" style={{ stroke: c }} />}
                  {s.pts.length === 1 && showRange && last.lo !== null && last.hi !== null && (
                    <line
                      x1={sx(last.x)}
                      x2={sx(last.x)}
                      y1={sy(last.lo)}
                      y2={sy(last.hi)}
                      className="series-line"
                      style={{ stroke: c, opacity: 0.35 }}
                    />
                  )}
                  <circle cx={sx(last.x)} cy={sy(last.y)} r={4} className="end-dot" style={{ fill: c }} />
                </g>
              );
            })}

            {/* focused run that isn't in the top-N: draw it in ink, with its band */}
            {focusSeries && !hlSet.has(focusId) && (
              <g>
                {showRange && band(focusSeries.pts) && (
                  <path d={band(focusSeries.pts)} className="band" style={{ fill: "var(--ink)", opacity: 0.08 }} />
                )}
                {focusSeries.pts.length > 1 && (
                  <path d={path(focusSeries.pts)} className="series-line" style={{ stroke: "var(--ink)" }} />
                )}
                <circle
                  cx={sx(focusSeries.pts[focusSeries.pts.length - 1].x)}
                  cy={sy(focusSeries.pts[focusSeries.pts.length - 1].y)}
                  r={4}
                  className="end-dot"
                  style={{ fill: "var(--ink)" }}
                />
              </g>
            )}

            {/* crosshair */}
            {hoverX !== null && (
              <line className="crosshair" x1={sx(hoverX)} x2={sx(hoverX)} y1={M.t} y2={M.t + ih} />
            )}
            {hoverX !== null &&
              tip?.rows.map(({ id, p }) => (
                <circle
                  key={`h${id}`}
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={4}
                  className="end-dot"
                  style={{ fill: colorMap.get(id) || "var(--ink)" }}
                />
              ))}
          </svg>
          {tip && tip.rows.length > 0 && (
            <div
              className="tooltip"
              style={{
                left: tip.flip ? undefined : tip.left + 12,
                right: tip.flip ? W - tip.left + 12 : undefined,
                top: 8,
              }}
            >
              <div className="tooltip-title">Chunk {hoverX}</div>
              {tip.rows.slice(0, 9).map(({ id, p }) => (
                <div key={id} className={"tooltip-row" + (id === focusId ? " focus" : "")}>
                  <span className="line-key" style={{ background: colorMap.get(id) || "var(--ink)" }} />
                  <strong>{fmtMetric(metric, p.y)}</strong>
                  <span className="muted">#{id}</span>
                  {showRange && p.lo !== null && p.hi !== null && (
                    <span className="muted tiny">
                      [{fmtMetric(metric, p.lo)}, {fmtMetric(metric, p.hi)}]
                    </span>
                  )}
                </div>
              ))}
              {focusId !== null && focusId !== undefined && runStatus.get(focusId) && (
                <div className="muted tiny">
                  #{focusId} is {runStatus.get(focusId)} · click to pin
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function HistoryTable({ series, maxX, metric, colorMap }) {
  const cols = Array.from({ length: maxX }, (_, i) => i + 1);
  return (
    <div className="table-wrap chart-table">
      <table className="table mini">
        <thead>
          <tr>
            <th>run</th>
            {cols.map((c) => (
              <th key={c} className="num">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {series.map((s) => (
            <tr key={s.id}>
              <td>
                <span className="line-key" style={{ background: colorMap.get(s.id) || "var(--ink)" }} /> #{s.id}
              </td>
              {cols.map((c) => {
                const p = s.pts.find((q) => q.x === c);
                return (
                  <td key={c} className="num">
                    {p ? fmtMetric(metric, p.y) : ""}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
