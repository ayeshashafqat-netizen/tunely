// Small presentational pieces: status pills, meters, tabs.

const STATUS_TONE = {
  running: "good",
  active: "good",
  completed: "done",
  stopped: "neutral",
  budget_exhausted: "warning",
  failed: "critical",
};

const STATUS_ICON = {
  good: "●",
  done: "✓",
  neutral: "■",
  warning: "▲",
  critical: "✕",
};

export function StatusPill({ status, live, small }) {
  const tone = STATUS_TONE[status] || "neutral";
  const label = (status || "unknown").replace(/_/g, " ");
  return (
    <span className={`pill tone-${tone}${small ? " pill-sm" : ""}`}>
      {live ? (
        <span className="live-dot" title="engine is live" aria-label="live" />
      ) : (
        <span className="pill-icon" aria-hidden="true">
          {STATUS_ICON[tone]}
        </span>
      )}
      {label}
      {live && <span className="sr-only"> (live)</span>}
    </span>
  );
}

export function Meter({ label, value, max, format, note }) {
  if (max === null || max === undefined) return null;
  const frac = max > 0 ? Math.min(1, Math.max(0, value / max)) : 0;
  const tone = frac >= 0.95 ? "critical" : frac >= 0.8 ? "warning" : "ok";
  return (
    <div className="meter">
      <div className="meter-head">
        <span className="meter-label">{label}</span>
        <span className="meter-value">
          <strong>{format(value)}</strong>
          <span className="muted"> / {format(max)}</span>
          <span className="muted"> · {Math.round(frac * 100)}%</span>
          {tone !== "ok" && (
            <span className={`meter-flag tone-text-${tone}`}>{tone === "critical" ? " ✕ at limit" : " ▲ near limit"}</span>
          )}
        </span>
      </div>
      <div
        className={`meter-track meter-${tone}`}
        role="meter"
        aria-valuemin={0}
        aria-valuemax={max}
        aria-valuenow={value}
        aria-label={label}
      >
        <div className="meter-fill" style={{ width: `${frac * 100}%` }} />
      </div>
      {note && <div className="muted tiny">{note}</div>}
    </div>
  );
}

export function Tabs({ tabs, active, onChange }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button
          key={t.id}
          role="tab"
          aria-selected={active === t.id}
          className={"tab" + (active === t.id ? " active" : "")}
          onClick={() => onChange(t.id)}
        >
          {t.label}
          {t.count !== undefined && <span className="tab-count">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function Swatch({ color, line = true }) {
  if (!color) return <span className="swatch swatch-empty" aria-hidden="true" />;
  return <span className={line ? "line-key" : "swatch"} style={{ background: color }} aria-hidden="true" />;
}
