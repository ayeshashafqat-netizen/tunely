"""``tunely`` command line: start / stop / status the server and dashboard, run a demo."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import typer

from . import __version__, settings

app = typer.Typer(add_completion=False, help="Tunely: run hundreds of RAG and fine-tuning configs at once.")


def _pidfile() -> Path:
    return settings.home() / "server.pid"


def _running_pid() -> int | None:
    pf = _pidfile()
    if not pf.exists():
        return None
    try:
        pid = int(pf.read_text().split()[0])
    except (ValueError, IndexError):
        return None
    return pid if _pid_alive(pid) else None


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        # os.kill(pid, 0) would *terminate* the process on Windows; ask the OS instead.
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _url(host: str, port: int) -> str:
    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    return f"http://{shown}:{port}"


@app.command()
def start(
    host: str = typer.Option("127.0.0.1", help="Interface to bind (0.0.0.0 to expose)."),
    port: int = typer.Option(settings.DEFAULT_PORT, help="Port for the API and dashboard."),
    detach: bool = typer.Option(False, "--detach", "-d", help="Run in the background and return."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the dashboard in a browser."),
):
    """Start the Tunely server and dashboard."""
    pid = _running_pid()
    if pid:
        typer.echo(f"Tunely is already running (pid {pid}) — {_url(host, port)}")
        raise typer.Exit(0)
    url = _url(host, port)
    if detach:
        log = settings.home() / "server.log"
        cmd = [sys.executable, "-m", "tunely.cli", "start", "--host", host, "--port", str(port), "--no-open"]
        kwargs: dict = {"stdout": open(log, "ab"), "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kwargs)
        for _ in range(50):
            time.sleep(0.2)
            if _running_pid():
                break
        typer.echo(f"Tunely server started (pid {proc.pid}) — dashboard at {url}  (logs: {log})")
        if open_browser:
            webbrowser.open(url)
        return

    import uvicorn

    from .server import create_app

    _pidfile().write_text(f"{os.getpid()} {host} {port}")
    typer.echo(f"Tunely {__version__} — dashboard at {url}  (state: {settings.db_path()})")
    if open_browser:
        webbrowser.open(url)
    try:
        uvicorn.run(create_app(), host=host, port=port, log_level="warning")
    finally:
        try:
            _pidfile().unlink()
        except FileNotFoundError:
            pass


@app.command()
def stop():
    """Stop a server started with ``tunely start``."""
    pid = _running_pid()
    if not pid:
        typer.echo("Tunely is not running.")
        raise typer.Exit(0)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        typer.echo(f"Could not stop pid {pid}: {exc}")
        raise typer.Exit(1)
    for _ in range(25):
        time.sleep(0.2)
        if not _running_pid():
            break
    try:
        _pidfile().unlink()
    except FileNotFoundError:
        pass
    typer.echo(f"Stopped Tunely (pid {pid}).")


@app.command()
def status():
    """Show whether the server is running and list recent experiments."""
    from .store import Store

    pid = _running_pid()
    if pid:
        parts = _pidfile().read_text().split()
        typer.echo(f"server: running (pid {pid}) — {_url(parts[1], int(parts[2])) if len(parts) == 3 else ''}")
    else:
        typer.echo("server: not running (start it with `tunely start`)")
    typer.echo(f"state:  {settings.db_path()}")
    exps = Store().list_experiments()[:10]
    if not exps:
        typer.echo("no experiments yet")
    for e in exps:
        typer.echo(f"  #{e['id']:<4} {e['name'][:32]:<32} {e['kind']:<6} {e['status']:<16} "
                   f"{e['run_count']:>4} runs  ${e['spent_usd']:.4f}  {e['elapsed_s']:.0f}s")


@app.command()
def demo(
    seconds_per_sample: float = typer.Option(0.02, help="Simulated work per sample."),
    samples: int = typer.Option(600, help="Samples in the simulated eval set."),
    chunks: int = typer.Option(8, help="Number of data chunks."),
    configs: int = typer.Option(64, help="Configs sampled from the 162-config space."),
    max_cost: float = typer.Option(20.0, help="Spend limit in USD (simulated)."),
    max_minutes: float = typer.Option(15.0, help="Time limit in minutes."),
):
    """Run a simulated RAG sweep with the automation agent (no keys or GPU needed)."""
    from .demo import main

    main(seconds_per_sample=seconds_per_sample, num_samples=samples, num_chunks=chunks,
         num_configs=configs, max_cost_usd=max_cost, max_minutes=max_minutes)


@app.command()
def version():
    """Print the Tunely version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
