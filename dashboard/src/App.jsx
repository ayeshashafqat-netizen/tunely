import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { usePoll } from "./hooks.js";
import Sidebar from "./components/Sidebar.jsx";
import ExperimentView from "./components/ExperimentView.jsx";
import { Toasts, ConfirmModal } from "./components/Overlays.jsx";

export default function App() {
  const exps = usePoll(api.experiments, { key: "all", resetKey: "all", interval: 2000 });
  const list = exps.data || [];
  const [selectedId, setSelectedId] = useState(null);
  const userPicked = useRef(false);

  // Auto-select the newest experiment (and follow new ones) until the user picks one.
  useEffect(() => {
    if (!list.length) return;
    const newest = list.reduce((a, b) => ((b.created_at || 0) > (a.created_at || 0) ? b : a));
    const stillThere = list.some((e) => e.id === selectedId);
    if (!stillThere || (!userPicked.current && newest.id !== selectedId)) setSelectedId(newest.id);
  }, [list, selectedId]);

  const select = (id) => {
    userPicked.current = true;
    setSelectedId(id);
  };

  // toasts
  const [toasts, setToasts] = useState([]);
  const notify = useCallback((kind, text, title) => {
    const id = Math.random().toString(36).slice(2);
    setToasts((t) => [...t, { id, kind, text, title }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), kind === "error" || kind === "rejected" ? 9000 : 6000);
  }, []);
  const dismiss = (id) => setToasts((t) => t.filter((x) => x.id !== id));

  // confirm dialog (promise based)
  const [confirmState, setConfirmState] = useState(null);
  const confirm = useCallback(
    (opts) => new Promise((resolve) => setConfirmState({ ...opts, resolve })),
    []
  );
  const closeConfirm = (ok) => {
    confirmState?.resolve(ok);
    setConfirmState(null);
  };

  const selected = list.find((e) => e.id === selectedId) || null;
  const unreachable = exps.error && !exps.data;

  return (
    <div className="app">
      <Sidebar
        experiments={list}
        loading={exps.loading}
        error={exps.error}
        selectedId={selectedId}
        onSelect={select}
      />
      <main className="main">
        {unreachable ? (
          <div className="empty-state">
            <h2>Can’t reach the Tunely server</h2>
            <p>
              The dashboard polls <code>/api/experiments</code> and got: <em>{exps.error.message}</em>
            </p>
            <p>
              Start it with <code>tunely start</code> (default port 8851). This page retries every 2 seconds.
            </p>
          </div>
        ) : !exps.loading && list.length === 0 ? (
          <NoExperiments />
        ) : selected ? (
          <ExperimentView key={selected.id} summary={selected} notify={notify} confirm={confirm} />
        ) : (
          <div className="empty-state muted">Loading…</div>
        )}
      </main>
      <Toasts toasts={toasts} onDismiss={dismiss} />
      {confirmState && <ConfirmModal {...confirmState} onClose={closeConfirm} />}
    </div>
  );
}

function NoExperiments() {
  return (
    <div className="empty-state">
      <h2>No experiments yet</h2>
      <p>Tunely shows experiments here as soon as an engine starts one. Try the simulated demo:</p>
      <pre className="code">tunely demo</pre>
      <p>or run an experiment from a notebook:</p>
      <pre className="code">{`from tunely import Experiment, GridSearch, Budget

exp = Experiment("my-rag-sweep")
exp.run(GridSearch({"top_k": [3, 5, 8]}), worker=..., data=..., num_chunks=8,
        budget=Budget(max_cost_usd=5))`}</pre>
      <p className="muted">This page refreshes automatically.</p>
    </div>
  );
}
