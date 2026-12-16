"""Notebook helpers: open the dashboard next to your experiment (local Jupyter or Colab).

    import tunely.notebook as tn
    tn.dashboard()          # starts the server in this kernel if needed and shows it
"""

from __future__ import annotations

import socket
import threading
import time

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
