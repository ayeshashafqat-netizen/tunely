"""``tunely`` command line: start / stop / status the server and dashboard, run a demo, copy the
tutorials (``init``) and check the setup (``doctor``)."""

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


TUTORIALS = ["01_rag_fiqa.ipynb", "02_sft.ipynb", "03_dpo.ipynb", "04_grpo_gsm8k.ipynb",
             "05_local_model_gpu.ipynb"]
RAW = "https://raw.githubusercontent.com/ayeshashafqat-netizen/tunely/main/notebooks/"


def _tutorial_source() -> Path | None:
    """Bundled notebooks (installed package) or the repo's notebooks/ (editable install)."""
    here = Path(__file__).resolve().parent
    for cand in (here / "_notebooks", here.parents[1] / "notebooks"):
        if (cand / TUTORIALS[0]).exists():
            return cand
    return None


@app.command()
def init(
    dest: Path = typer.Argument(Path("tunely_tutorials"), help="Folder to copy the tutorials into."),  # noqa: B008
    force: bool = typer.Option(False, "--force", help="Overwrite notebooks that already exist."),
):
    """Copy the tutorial notebooks into a folder, ready to open in Jupyter or VS Code."""
    import shutil
    import urllib.request

    dest.mkdir(parents=True, exist_ok=True)
    src = _tutorial_source()
    copied, skipped = [], []
    for name in TUTORIALS:
        target = dest / name
        if target.exists() and not force:
            skipped.append(name)
            continue
        if src is not None and (src / name).exists():
            shutil.copyfile(src / name, target)
        else:
            try:
                with urllib.request.urlopen(RAW + name, timeout=30) as r:
                    target.write_bytes(r.read())
            except OSError as exc:
                typer.echo(f"could not get {name}: {exc}", err=True)
                continue
        copied.append(name)
    for name in copied:
        typer.echo(f"  copied  {dest / name}")
    for name in skipped:
        typer.echo(f"  kept    {dest / name} (exists; --force to overwrite)")
    typer.echo("Next: `tunely start`, then open a notebook. 01 runs on CPU; 02-05 want a GPU.")


def _dist_version(*names: str) -> str | None:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as dist_version

    for name in names:
        try:
            return dist_version(name)
        except PackageNotFoundError:
            continue
    return None


@app.command()
def doctor():
    """Check this machine: Python, installed extras, GPU, API keys, state folder and server."""
    import platform
    import socket

    ok, warn, bad = "  ok ", "  -- ", "  !! "
    problems = 0

    def line(mark: str, text: str) -> None:
        typer.echo(f"{mark}{text}")

    typer.echo(f"Tunely {__version__}")
    py = sys.version_info
    if py >= (3, 10):
        line(ok, f"Python {py.major}.{py.minor}.{py.micro} on {platform.system()} {platform.release()}")
    else:
        line(bad, f"Python {py.major}.{py.minor}: Tunely needs 3.10 or newer")
        problems += 1
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        line(ok, "running in Google Colab")

    typer.echo("Extras")
    groups = {
        "rag (RAG on CPU)": [("litellm",), ("datasets",), ("langchain-text-splitters",),
                             ("sentence-transformers",), ("faiss-cpu", "faiss-gpu", "faiss")],
        "fit (fine-tuning)": [("torch",), ("transformers",), ("trl",), ("peft",), ("accelerate",)],
        "local models": [("transformers",), ("torch",)],
        "tracking (MLflow)": [("mlflow-skinny", "mlflow")],
        "multigpu (Ray)": [("ray",)],
        "notebook panel": [("ipywidgets",)],
    }
    for group, pkgs in groups.items():
        found = [(alts[0], _dist_version(*alts)) for alts in pkgs]
        missing = [n for n, v in found if v is None]
        if not missing:
            line(ok, f"{group}: " + ", ".join(f"{n} {v}" for n, v in found))
        else:
            line(warn, f"{group}: missing {', '.join(missing)}")
    vllm = _dist_version("vllm")
    line(ok if vllm else warn, f"vLLM {vllm} (fast local models on GPU)" if vllm
         else "vLLM not installed: local models use Transformers (slower); `pip install vllm` on a GPU machine")

    typer.echo("GPU")
    if _dist_version("torch"):
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    prop = torch.cuda.get_device_properties(i)
                    line(ok, f"cuda:{i} {prop.name}, {prop.total_memory / 2**30:.0f} GB, "
                             f"compute {prop.major}.{prop.minor}")
            else:
                line(warn, f"no CUDA GPU visible to torch {torch.__version__}: fine for RAG, "
                           "fine-tuning needs an NVIDIA GPU (Colab: Runtime > Change runtime type > T4 GPU)")
        except Exception as exc:  # noqa: BLE001
            line(bad, f"torch failed to load: {exc}")
            problems += 1
    else:
        line(warn, "torch not installed (only needed for fine-tuning and local models)")

    typer.echo("API keys (values are never shown)")
    keys = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "HF_TOKEN"]
    present = [k for k in keys if os.environ.get(k)]
    line(ok if present else warn, ("set: " + ", ".join(present)) if present
         else "none set: RAG tutorials fall back to offline stand-ins")

    typer.echo("State")
    home = settings.home()
    try:
        probe = home / ".doctor-write-test"
        probe.write_text("ok")
        probe.unlink()
        line(ok, f"{home} is writable (database: {settings.db_path().name})")
    except OSError as exc:
        line(bad, f"{home} is not writable: {exc} (set TUNELY_HOME to another folder)")
        problems += 1
    pid = _running_pid()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        port_busy = sock.connect_ex(("127.0.0.1", settings.DEFAULT_PORT)) == 0
    if pid:
        line(ok, f"server running (pid {pid})")
    elif port_busy:
        line(warn, f"port {settings.DEFAULT_PORT} is in use by another program: `tunely start --port 8860`")
    else:
        line(ok, f"server not running; port {settings.DEFAULT_PORT} is free for `tunely start`")
    typer.echo("All checks passed." if problems == 0 else f"{problems} problem(s) found.")
    raise typer.Exit(code=1 if problems else 0)


@app.command()
def version():
    """Print the Tunely version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
