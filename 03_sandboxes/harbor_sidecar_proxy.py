# ---
# cmd: ["uv", "run", "--python", "3.12", "--script", "03_sandboxes/harbor_sidecar_proxy.py"]
# args: ["--n-parallel", "2"]
# env: {"PYTHONWARNINGS": "error,ignore::DeprecationWarning,ignore::ResourceWarning,ignore::SyntaxWarning"}
# pytest: false
# ---

# # Inject Secrets into Harbor agents with a proxy Sidecar

# [Harbor](https://docs.harborframework.com) is a framework for evaluating and
# optimizing agents and language models in sandboxed environments such as [Modal
# Sandboxes](https://modal.com/docs/guide/sandboxes). In Harbor, the agent runs directly
# inside the Sandbox, meaning its entire environment, including secrets, is visible to
# any code the agent executes. As a result, any command the agent runs can read or leak
# those credentials.
#
# A [Sidecar](https://modal.com/docs/guide/sandbox-sidecars) solves this by running an
# isolated container on the same host as the main Sandbox, connected over a low-latency
# local bridge network. Because the Sandbox cannot access the Sidecar's filesystem or
# environment, it can only talk to the specific endpoints the Sidecar exposes. This lets
# you store secrets in the Sidecar and proxy requests without ever exposing
# credentials to the agent's execution environment.
#
# In this example, we'll use Harbor's default proxy Sidecar to inject secrets into
# upstream LLM API calls. Then, we swap in a custom proxy to show how you can run
# arbitrary request-level logic in a Sidecar, such as routing calls across different
# Model APIs, redacting payloads, or, as we do here, inspecting requests to block
# specific tool calls.

# ## Set up
#
# This script requires some dependencies to be installed locally. We include the
# following [inline script metadata](https://peps.python.org/pep-0723/) so that
# tools like [`uv`](https://docs.astral.sh/uv/) can automatically install these
# dependencies.
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "harbor[modal]==0.28.0",
#   "modal~=1.6.3",
# ]
# ///
#
# To run this example:
#
# ```shell
# uv run --python 3.12 --script 03_sandboxes/harbor_sidecar_proxy.py
# ```

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

# ## Choose an upstream
#
# You can inject secrets into calls to whichever upstream LLM API you use. Here we'll
# create a [Model API](https://modal.com/docs/guide/model-apis) to get an
# OpenAI-compatible LLM endpoint which, by default, is protected by a [Proxy
# Token](https://modal.com/docs/guide/webhook-proxy-auth). We store its credentials in a
# [Modal Secret](https://modal.com/docs/guide/secrets) that is mounted only on the
# Sidecar, so the untrusted code running in the Sandbox can never see them:
#
# ```shell
# modal workspace proxy-tokens create --name example-harbor-token
# modal workspace proxy-tokens allow <token-id> main
# modal secret create example-proxy-token \
#   MODAL_PROXY_TOKEN_ID=<token-id> MODAL_PROXY_TOKEN_SECRET=<token-secret>
# ```

ENDPOINT_NAME = "example-harbor-sidecar"
MODEL = "moonshotai/Kimi-K3.1-Pro"
SECRET_NAME = "example-proxy-token"
SIDECAR_NAME = "egress-proxy"

ENDPOINT_CLI = [sys.executable, "-m", "modal", "endpoint"]


def create_endpoint_if_missing() -> None:
    endpoints = json.loads(
        subprocess.check_output([*ENDPOINT_CLI, "list", "--json"], text=True)
    )
    if any(endpoint["name"] == ENDPOINT_NAME for endpoint in endpoints):
        return
    subprocess.run(
        [
            *ENDPOINT_CLI,
            "create",
            "--shared",
            "--name",
            ENDPOINT_NAME,
            "--model",
            MODEL,
        ],
        check=True,
    )


def wait_for_endpoint_host() -> str:
    deadline = time.monotonic() + 600
    while True:
        info = json.loads(
            subprocess.check_output(
                [*ENDPOINT_CLI, "info", ENDPOINT_NAME, "--json"], text=True
            )
        )
        if info["status"] == "live" and info["service_url"]:
            return urlparse(info["service_url"]).hostname
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Model API {ENDPOINT_NAME!r}.")
        time.sleep(5)


# ## Define the task
#
# A Harbor [task](https://docs.harborframework.com/tasks/overview) is a directory of
# files that sets up the environment, instructs the agent, and verifies the result. Each
# attempt at the task is a trial, which runs in its own environment (a Sandbox and its
# Sidecars). Our task asks the agent to create a file; `tests/test.sh` checks it and
# writes `1` or `0` to `reward.txt`, Harbor's pass/fail file. We block the Sandbox's
# outbound network with `network_mode = "no-network"`, so the Sidecar is the agent's
# only way to make LLM calls.

TASK_FILES = {
    "task.toml": """schema_version = "1.4"
[environment]
network_mode = "no-network"
workdir = "/app"
[agent]
timeout_sec = 600
""",
    "environment/Dockerfile": """FROM python:3.12-slim
RUN pip install uv
RUN uv python install 3.12 \\
    && uv tool install --python 3.12 mini-swe-agent==2.4.6 \\
        --with 'litellm[mcp]==1.112.3' --with orjson==3.13.0 --with fastapi==0.165.2
WORKDIR /app
""",
    "instruction.md": (
        "Create the file `hello.txt` in `/app` containing exactly: "
        "hello from a Sidecar\n"
    ),
    "tests/test.sh": """#!/bin/bash
if [ "$(cat /app/hello.txt 2>/dev/null)" = "hello from a Sidecar" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
  exit 1
fi
""",
}

# ## Use the default proxy
#
# Omitting `command`, `image`, and `files` runs Harbor's [default
# proxy](https://docs.harborframework.com/tasks/network-policies#modal-sidecars), which
# forwards requests to the upstream and fills in `{VAR}` header placeholders from the
# Sidecar's mounted secrets.


def default_sidecar(upstream_host: str) -> dict:
    return {
        "name": SIDECAR_NAME,
        "secrets": [SECRET_NAME],
        "allowed_hosts": [upstream_host],
        "env": {
            "HARBOR_PROXY_UPSTREAM": upstream_host,
            "HARBOR_PROXY_HEADERS": json.dumps(
                {
                    "Modal-Key": "{MODAL_PROXY_TOKEN_ID}",
                    "Modal-Secret": "{MODAL_PROXY_TOKEN_SECRET}",
                }
            ),
        },
    }


# ## Block `web_search` with a custom proxy
#
# What if your upstream hostname also provides tools like `web_search` and your agent
# uses them to reward hack? Those requests go to the same host as the agent's LLM calls,
# so the default proxy forwards them like any other request. To block them, we can run
# [mitmproxy](https://mitmproxy.org/) in a Sidecar, with an addon script that blocks any
# request that includes a non-`function` tool.

FILTER_ADDON = """\
import os

from mitmproxy import http


def request(flow: http.HTTPFlow) -> None:
    body = flow.request.json() if flow.request.content else {}
    tools = body.get("tools") or []
    if "web_search_options" in body or any(t.get("type") != "function" for t in tools):
        flow.response = http.Response.make(403, b"only function tools are allowed")
        return
    flow.request.headers.pop("authorization", None)
    flow.request.headers["Modal-Key"] = os.environ["MODAL_PROXY_TOKEN_ID"]
    flow.request.headers["Modal-Secret"] = os.environ["MODAL_PROXY_TOKEN_SECRET"]
"""


def custom_sidecar(addon_file: Path, upstream_host: str) -> dict:
    return {
        "name": SIDECAR_NAME,
        "image": "mitmproxy/mitmproxy:12.3.1",
        "command": [
            "mitmdump",
            "--mode",
            f"reverse:https://{upstream_host}@8080",
            "--scripts",
            "/opt/filter_addon.py",
        ],
        "files": {"/opt/filter_addon.py": str(addon_file)},
        "secrets": [SECRET_NAME],
        "allowed_hosts": [upstream_host],
        "ready_port": 8080,
    }


# ## Run the evals
#
# As an example, we run
# [`mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent) and point
# [`--base-url`](https://docs.harborframework.com/agents/base-url-management) at the
# Sidecar so all LLM traffic routes through it. Because the agent still expects an API
# key to start, we pass a dummy value while the Sidecar handles real authentication.


def run_trials(label: str, sidecar: dict, n_parallel: int) -> bool:
    jobs = Path(tempfile.mkdtemp(prefix=f"harbor-{label}-"))
    with tempfile.TemporaryDirectory() as tmp:
        task = Path(tmp) / "task"
        for name, contents in TASK_FILES.items():
            path = task / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
            if name.endswith(".sh"):
                path.chmod(0o755)
        subprocess.run(
            [
                "harbor",
                "run",
                "--path",
                str(task),
                "--agent",
                "mini-swe-agent",
                "--model",
                f"openai/{MODEL}",
                "--base-url",
                f"http://{SIDECAR_NAME}:8080/v1",
                "--ae",
                "MSWEA_API_KEY=dummy",
                "--ak",
                "skip_install=true",
                "--env",
                "modal",
                "--ek",
                f"sidecars={json.dumps([sidecar])}",
                "--n-samples",
                str(n_parallel),
                "--n-concurrent",
                str(n_parallel),
                "--jobs-dir",
                str(jobs),
                "--yes",
                "--quiet",
            ],
            check=True,
        )
        rewards = [p.read_text().strip() for p in jobs.glob("**/reward.txt")]
    passed = sum(r == "1" for r in rewards)
    print(f"{label} proxy: {passed}/{n_parallel} trials passed (logs: {jobs})")
    return passed == n_parallel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Harbor evals with secrets injected by a Sidecar proxy."
    )
    parser.add_argument("--n-parallel", type=int, default=8)
    args = parser.parse_args()

    create_endpoint_if_missing()
    upstream_host = wait_for_endpoint_host()

    default_ok = run_trials("default", default_sidecar(upstream_host), args.n_parallel)

    with tempfile.TemporaryDirectory() as tmp:
        addon_file = Path(tmp) / "filter_addon.py"
        addon_file.write_text(FILTER_ADDON)
        custom_ok = run_trials(
            "custom", custom_sidecar(addon_file, upstream_host), args.n_parallel
        )

    if not (default_ok and custom_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
