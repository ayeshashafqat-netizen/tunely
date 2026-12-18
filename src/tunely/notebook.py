"""Notebook helpers.

    import tunely.notebook as tn
    handle = exp.run_evals(configs, data, background=True)
    tn.panel(exp)           # live leaderboard + Stop / Resume / Clone / Delete, right in the notebook
    tn.dashboard()          # the full web dashboard (local Jupyter; Colab may ask for a token)

``panel`` is drawn with notebook widgets, so it works in Colab without serving a web page. Start
the experiment with ``background=True`` so the notebook stays free to handle button clicks.
"""

from __future__ import annotations

import html
import json
import socket
import threading
import time
from typing import Any

from . import settings

_server_thread: threading.Thread | None = None


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_server(port: int = settings.DEFAULT_PORT) -> None:
    """Run the Tunely server in a background thread of this kernel (no-op if one is listening)."""
    global _server_thread
    if _port_open(port):
        return
    import uvicorn

    from .server import create_app

    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
    _server_thread = threading.Thread(target=server.run, name="tunely-server", daemon=True)
    _server_thread.start()
    for _ in range(50):
        if _port_open(port):
            return
        time.sleep(0.1)
    raise RuntimeError(f"Tunely server did not start on port {port}")


def dashboard(port: int = settings.DEFAULT_PORT, height: int = 900, inline: bool = True) -> None:
    start_server(port)
    try:
        from google.colab import output  # type: ignore

        if inline:
            output.serve_kernel_port_as_iframe(port, height=str(height))
        else:
            output.serve_kernel_port_as_window(port)
        return
    except ImportError:
        pass
    from IPython.display import IFrame, Markdown, display

    url = f"http://localhost:{port}"
    display(Markdown(f"Tunely dashboard: [{url}]({url})"))
    if inline:
        display(IFrame(url, width="100%", height=height))


# --------------------------------------------------------------------------- control panel

_LIVE = {"created", "running"}


def _fmt_est(row: dict, metric: str) -> str:
    v = row.get(metric)
    if v is None:
        return "–"
    ci = row.get(f"{metric}_ci")
    rng = f" <small style='opacity:.65'>[{ci[0]:.3f}, {ci[1]:.3f}]</small>" if ci else ""
    return f"{v:.4f}{rng}"


def _varying_keys(configs: list[dict]) -> list[str]:
    from .spec import flatten

    flat = [flatten(c) for c in configs]
    keys = sorted({k for f in flat for k in f})
    return [k for k in keys if len({json.dumps(f.get(k), sort_keys=True, default=str) for f in flat}) > 1]


def render_panel_html(results, top: int | None = 20) -> str:
    """The panel's status line and leaderboard as HTML (also usable on its own)."""
    exp = results.experiment
    budget = exp.get("budget") or {}
    goals = results._goals(None)
    metric = goals[0].metric if goals else None
    board = results.leaderboard(top=top)
    runs = results.runs()
    keys = _varying_keys([r["config"] for r in runs]) or []
    limits = []
    if budget.get("max_cost_usd") is not None:
        limits.append(f"${exp['spent_usd']:.4f} of ${budget['max_cost_usd']:g}")
    else:
        limits.append(f"${exp['spent_usd']:.4f} spent")
    if budget.get("max_minutes") is not None:
        limits.append(f"{exp['elapsed_s'] / 60:.1f} of {budget['max_minutes']:g} min")
    else:
        limits.append(f"{exp['elapsed_s'] / 60:.1f} min")
    counts: dict[str, int] = {}
    for r in runs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    count_txt = ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
    head = (f"<div style='font-family:system-ui,sans-serif;margin-bottom:6px'><b>#{exp['id']} "
            f"{html.escape(exp['name'])}</b> — <b>{html.escape(exp['status'])}</b> · {' · '.join(limits)} · "
            f"{len(runs)} runs ({count_txt})</div>")
    cols = ["rank", "run", "status", "chunks", html.escape(metric or "score"), "cost / sample", "origin",
            *[html.escape(k) for k in keys]]
    th = "".join(f"<th style='text-align:left;padding:3px 8px'>{c}</th>" for c in cols)
    rows = []
    total = exp.get("num_chunks") or "?"
    for row in board:
        cfg = row["config"]
        from .spec import flatten

        flat = flatten(cfg)
        cells = [str(row["rank"]), f"#{row['run_id']}", html.escape(row["status"]), f"{row['chunks']}/{total}",
                 _fmt_est(row, metric) if metric else "–",
                 "–" if row.get("cost_per_sample") is None else f"${row['cost_per_sample']:.5f}",
                 html.escape(row.get("origin") or ""),
                 *[html.escape(json.dumps(flat.get(k), default=str)) for k in keys]]
        style = "background:rgba(229,83,26,.12);" if row["rank"] == 1 else ""
        if row["status"] in ("stopped", "failed"):
            style += "opacity:.6;"
        rows.append(f"<tr style='{style}'>" + "".join(
            f"<td style='padding:3px 8px;font-family:ui-monospace,monospace;font-size:12px'>{c}</td>"
            for c in cells) + "</tr>")
    table = (f"<table style='border-collapse:collapse;font-size:12px'><tr>{th}</tr>{''.join(rows)}</table>"
             if rows else "<i>Waiting for the first chunk to finish…</i>")
    return head + table


class Panel:
    """Live leaderboard and IC Ops buttons for an experiment, as notebook widgets."""

    def __init__(self, experiment, refresh: float = 2.0, top: int | None = 20):
        import ipywidgets as W

        self.exp = experiment
        self.refresh = refresh
        self.top = top
        self._closed = False
        self.view = W.HTML()
        self.run_picker = W.Dropdown(description="Run", layout=W.Layout(width="150px"))
        self.overrides = W.Text(placeholder='clone changes, e.g. {"top_k": 8}', layout=W.Layout(width="260px"))
        self.warm = W.Checkbox(value=False, description="warm start", indent=False, layout=W.Layout(width="110px"))
        self.message = W.HTML()
        buttons = []
        for label, style, handler in (("Stop", "warning", self._stop), ("Resume", "success", self._resume),
                                      ("Clone", "info", self._clone), ("Delete", "danger", self._delete)):
            b = W.Button(description=label, button_style=style, layout=W.Layout(width="80px"))
            b.on_click(handler)
            buttons.append(b)
        end = W.Button(description="End experiment", layout=W.Layout(width="130px"))
        end.on_click(self._end)
        again = W.Button(description="Refresh", layout=W.Layout(width="80px"))
        again.on_click(lambda _: self.update())
        self.widget = W.VBox([
            self.view,
            W.HBox([self.run_picker, *buttons, self.overrides, self.warm]),
            W.HBox([again, end, self.message]),
        ])
        self.update()
        self._thread = threading.Thread(target=self._loop, name="tunely-panel", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ refresh

    def update(self) -> None:
        if self.exp.id is None:
            self.view.value = "<i>Start the experiment with background=True, then the panel fills in.</i>"
            return
        results = self.exp.results()
        self.view.value = render_panel_html(results, self.top)
        options = [(f"#{r['id']} ({r['status']})", r["id"]) for r in results.runs()]
        current = self.run_picker.value
        self.run_picker.options = options
        if current in [v for _, v in options]:
            self.run_picker.value = current

    def _loop(self) -> None:
        while not self._closed:
            time.sleep(self.refresh)
            try:
                self.update()
                if self.exp.id is not None and self.exp.results().status not in _LIVE:
                    self.update()
                    return
            except Exception as exc:  # noqa: BLE001 — a display glitch must never touch the experiment
                self.message.value = f"<span style='color:#c2410c'>panel refresh failed: {html.escape(str(exc))}</span>"

    def close(self) -> None:
        self._closed = True

    # ------------------------------------------------------------------ ops

    def _report(self, row: dict) -> None:
        ok = row.get("status") == "applied"
        colour = "#3da35d" if ok else "#c2410c"
        text = row.get("message") or row.get("status")
        new = row.get("result_run_id")
        extra = f" → new run #{new}" if new else ""
        self.message.value = f"<span style='color:{colour}'>{html.escape(str(text))}{extra}</span>"
        self.update()

    def _selected(self) -> int | None:
        if self.run_picker.value is None:
            self.message.value = "<span style='color:#c2410c'>Pick a run first.</span>"
        return self.run_picker.value

    def _stop(self, _: Any) -> None:
        if (rid := self._selected()) is not None:
            self._report(self.exp.stop(rid))

    def _resume(self, _: Any) -> None:
        if (rid := self._selected()) is not None:
            self._report(self.exp.resume(rid))

    def _delete(self, _: Any) -> None:
        if (rid := self._selected()) is not None:
            self._report(self.exp.delete(rid))

    def _clone(self, _: Any) -> None:
        if (rid := self._selected()) is None:
            return
        try:
            overrides = json.loads(self.overrides.value) if self.overrides.value.strip() else {}
        except json.JSONDecodeError as exc:
            self.message.value = f"<span style='color:#c2410c'>Clone changes must be JSON: {html.escape(str(exc))}</span>"
            return
        self._report(self.exp.clone(rid, overrides, warm_start=self.warm.value))

    def _end(self, _: Any) -> None:
        self._report(self.exp.stop_experiment())


def panel(experiment, refresh: float = 2.0, top: int | None = 20) -> Panel:
    """Show a live leaderboard with Stop / Resume / Clone / Delete for ``experiment``.

    Works in Colab and Jupyter (needs ``ipywidgets``, preinstalled in Colab). Start the experiment
    with ``background=True`` first, so the notebook can handle the button clicks while it runs.
    """
    from IPython.display import display

    p = Panel(experiment, refresh=refresh, top=top)
    display(p.widget)
    return p
