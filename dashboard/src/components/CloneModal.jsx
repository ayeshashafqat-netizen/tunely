import { useMemo, useState } from "react";
import { flatten, fmtValue } from "../util.js";
import { Modal } from "./Overlays.jsx";

export default function CloneModal({ run, onClose, onSubmit }) {
  const [text, setText] = useState("{\n  \n}");
  const [warm, setWarm] = useState(false);
  const flat = useMemo(() => flatten(run.config || {}), [run]);

  let parsed = null;
  let err = null;
  try {
    parsed = JSON.parse(text.trim() || "{}");
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      err = "Overrides must be a JSON object, e.g. {\"top_k\": 8}";
      parsed = null;
    }
  } catch (e) {
    err = e.message;
  }
  const unknown = parsed ? Object.keys(parsed).filter((k) => !(k in flat) && !(k in (run.config || {}))) : [];

  const addKey = (k) => {
    const base = parsed || {};
    if (k in base) return;
    setText(JSON.stringify({ ...base, [k]: flat[k] }, null, 2));
  };

  return (
    <Modal
      title={`Clone run #${run.id}`}
      onClose={onClose}
      wide
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button className="btn primary" disabled={!parsed} onClick={() => onSubmit(parsed, warm)}>
            Clone run
          </button>
        </>
      }
    >
      <div className="clone-grid">
        <div>
          <label className="field-block">
            <span>
              Config overrides (JSON). Dotted keys reach into nested config, e.g. <code>{'{"top_k": 8}'}</code> or{" "}
              <code>{'{"lora.r": 32}'}</code>. Leave <code>{"{}"}</code> for an exact copy.
            </span>
            <textarea
              className={"json-editor" + (err ? " invalid" : "")}
              value={text}
              spellCheck={false}
              rows={10}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && parsed) onSubmit(parsed, warm);
              }}
            />
          </label>
          {err ? (
            <div className="tone-text-critical small">✕ {err}</div>
          ) : (
            unknown.length > 0 && (
              <div className="tone-text-warning small">
                ▲ New key{unknown.length > 1 ? "s" : ""} not in the parent config: {unknown.join(", ")}
              </div>
            )
          )}
          <label className="checkbox">
            <input type="checkbox" checked={warm} onChange={(e) => setWarm(e.target.checked)} />
            <span>
              <strong>Warm start</strong> — start from the parent’s trained state. If the parent has no state yet or
              the change isn’t compatible, the engine falls back to a cold start and says so.
            </span>
          </label>
          <div className="muted tiny">The engine applies the clone between tasks; you’ll get a toast when it lands.</div>
        </div>
        <div>
          <div className="detail-title">Parent config — click a key to override it</div>
          <div className="kv-list">
            {Object.entries(flat).map(([k, v]) => (
              <button key={k} className="kv kv-btn" onClick={() => addKey(k)} title={JSON.stringify(v)}>
                <span className="kv-k">{k}</span>=<span className="kv-v">{fmtValue(v)}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    </Modal>
  );
}
