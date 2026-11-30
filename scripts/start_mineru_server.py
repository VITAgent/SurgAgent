"""Start the MinerU parsing server on a GPU machine.

Run this on the GPU machine after activating an environment with MinerU
installed:

    python scripts/start_mineru_server.py

If the parsing scripts run on a different machine, forward the port, e.g.:

    ssh -L 8888:localhost:8888 <user>@<gpu-host>

The pipeline then reaches the server at http://localhost:8888
(``export MINERU_SERVER_URL=http://localhost:8888``).

Backends
--------
pipeline   CPU-only. Works everywhere. ~86 quality score. Slow.
hybrid     GPU + CPU. Recommended when VRAM >= 4 GB.
vlm        Full 1.2B-param model. Best quality. Needs 8+ GB VRAM, Linux + vLLM.

First run downloads models (~20 GB). Pre-download with:

    mineru-models-download -s huggingface -m all

Options
-------
--host      Bind address (default 127.0.0.1 -- only the SSH tunnel can reach it)
--port      Port (default 8888 -- matches the tunnel above)
--backend   pipeline | hybrid | vlm | auto (default auto, detects GPU)
--workers   Number of uvicorn workers (default 1; keep at 1 for GPU to avoid OOM)
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import logging
import os
import shutil
import subprocess
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

def _require_mineru() -> None:
    if importlib.util.find_spec("mineru") is None:
        log.error(
            "MinerU is not installed.\n"
            "  pip install -r scripts/requirements_mineru_server.txt"
        )
        sys.exit(1)


def _auto_backend() -> str:
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            log.info("GPU: %s  (%.1f GB VRAM)", name, vram)
            if sys.platform.startswith("linux") and vram >= 8.0:
                return "vlm-auto-engine"
            return "hybrid-auto-engine"
    except ImportError:
        pass
    log.info("No GPU found -- using CPU pipeline backend")
    return "pipeline"


# ---------------------------------------------------------------------------
# Server launch
# ---------------------------------------------------------------------------

def _launch(host: str, port: int, backend: str, workers: int, *, enable_vlm_preload: bool = False) -> None:
    os.environ.setdefault("MINERU_BACKEND", backend)

    # Force CPU-only when pipeline backend is selected so that GPU memory
    # used by other processes on the server does not cause OOM errors.
    if backend == "pipeline" and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        log.info("pipeline backend: CUDA_VISIBLE_DEVICES='' (CPU-only mode)")

    # Try the installed CLI entry-point first (MinerU >= 0.9)
    entry = shutil.which("mineru-api")
    if entry:
        cmd = [entry, "--host", host, "--port", str(port)]
        if enable_vlm_preload:
            cmd.extend(["--enable-vlm-preload", "true"])
        log.info("Launching via:  %s", " ".join(cmd))
        log.info("Backend env:    MINERU_BACKEND=%s", backend)
        _print_ready(host, port)
        try:
            subprocess.run(cmd, check=True)
        except KeyboardInterrupt:
            log.info("Server stopped.")
        return

    # Fallback: launch with uvicorn directly
    _launch_uvicorn(host, port, backend, workers)


def _launch_uvicorn(host: str, port: int, backend: str, workers: int) -> None:
    try:
        import uvicorn  # noqa: PLC0415
    except ImportError:
        log.error("uvicorn not installed.  Run: pip install uvicorn")
        sys.exit(1)

    os.environ["MINERU_BACKEND"] = backend

    # Try known FastAPI app locations across MinerU versions
    app_paths = [
        "mineru.api.app:app",
        "mineru.api:app",
        "magic_pdf.apps.api:app",
    ]
    for app_path in app_paths:
        module = app_path.split(":")[0]
        if importlib.util.find_spec(module.replace(".", "/").split("/")[0]):
            try:
                importlib.import_module(module)
                log.info("Launching via uvicorn:  %s  (backend=%s)", app_path, backend)
                _print_ready(host, port)
                uvicorn.run(
                    app_path,
                    host=host,
                    port=port,
                    workers=workers,
                    log_level="info",
                )
                return
            except (ImportError, ModuleNotFoundError):
                continue

    log.error(
        "Could not find MinerU FastAPI app.\n"
        "  Make sure MinerU >= 0.9 is installed:\n"
        "  pip install -r scripts/requirements_mineru_server.txt"
    )
    sys.exit(1)


def _print_ready(host: str, port: int) -> None:
    log.info("=" * 50)
    log.info("Server binding to   http://%s:%d", host, port)
    log.info("Health check        http://%s:%d/health", host, port)
    log.info("API docs            http://%s:%d/docs", host, port)
    log.info("=" * 50)
    log.info("If the client runs on another machine, forward the port:")
    log.info("  ssh -L %d:<this-host>:%d <user>@<login-host>", port, port)
    log.info("Then set:  export MINERU_SERVER_URL=http://localhost:%d", port)
    log.info("=" * 50)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Start the MinerU PDF parsing server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--host", default="127.0.0.1",
                    help="Bind address. Keep 127.0.0.1 when using SSH tunnel.")
    ap.add_argument("--port", type=int, default=8888,
                    help="Port. Must match the SSH -L tunnel port.")
    ap.add_argument("--backend", default="auto",
                    choices=["pipeline", "hybrid-auto-engine", "vlm-auto-engine", "auto"],
                    help="Inference backend.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Uvicorn worker count. Keep 1 when using GPU.")
    ap.add_argument("--enable-vlm-preload", action="store_true",
                    help="Pre-load VLM model at startup (required for hybrid/vlm).")
    args = ap.parse_args()

    _require_mineru()
    backend = _auto_backend() if args.backend == "auto" else args.backend
    _launch(args.host, args.port, backend, args.workers, enable_vlm_preload=args.enable_vlm_preload)


if __name__ == "__main__":
    main()
