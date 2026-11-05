"""Serverless GPU deployment of the KB embedding server on Modal (#83).

Wraps :mod:`scripts.embed_server` in a Modal function with an A10G GPU and
exposes it as an HTTPS endpoint. The FastAPI app itself is unchanged --
``asgi_app`` just tunnels traffic into it. Embeddings therefore stay
byte-identical between "uvicorn on a RunPod pod" and "Modal serverless".

Setup::

    pip install modal
    modal token new

Deploy::

    modal deploy scripts/embed_server_modal.py

The deploy command prints the endpoint URL. Point the ablation sweep at
it::

    modal secret create embed-server-auth EMBED_SERVER_API_KEY=<random-token>

    python scripts/run_embedding_ablation.py \\
        --models bge-large-en-v1.5 e5-large-v2 \\
        --remote-endpoint https://<user>--kb-embed-server-fastapi-app.modal.run \\
        --remote-api-key-env EMBED_SERVER_API_KEY

Ephemeral dev loop (stays up while the shell is open)::

    modal serve scripts/embed_server_modal.py
"""

from __future__ import annotations

from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.110",
        "uvicorn[standard]",
        "torch==2.3.1",
        "transformers>=4.40",
        "sentence-transformers>=2.7",
        "numpy<2",
        "pyyaml",
        "requests",
        "pydantic>=2",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "surgagent"),
        remote_path="/root/SurgAgentGym/surgagent",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "configs"),
        remote_path="/root/SurgAgentGym/configs",
    )
    .add_local_file(
        str(PROJECT_ROOT / "scripts" / "embed_server.py"),
        remote_path="/root/SurgAgentGym/scripts/embed_server.py",
    )
    .env({"PYTHONPATH": "/root/SurgAgentGym"})
)

app = modal.App("kb-embed-server", image=image)

# HuggingFace cache survives between invocations so we don't pay download time
# on every cold start.
hf_cache = modal.Volume.from_name("kb-embed-hf-cache", create_if_missing=True)

# Optional API-key secret. Create once with:
#     modal secret create embed-server-auth EMBED_SERVER_API_KEY=<token>
# then pass ``secrets=[modal.Secret.from_name("embed-server-auth")]`` below.
_SECRETS = [modal.Secret.from_name("embed-server-auth", required_keys=["EMBED_SERVER_API_KEY"])]


@app.function(
    gpu="A10G",
    image=image,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=_SECRETS,
    timeout=60 * 60,
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
)
@modal.asgi_app()
def fastapi_app():
    """Expose the FastAPI embed server over Modal's HTTPS endpoint."""
    from scripts.embed_server import app as _app

    return _app
