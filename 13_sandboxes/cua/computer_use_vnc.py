# # Watch a Browser Use agent drive Chromium over VNC

# Computer-use agents are LLMs that can interact with a web browser in a loop.
# Rather than calling a fixed set of APIs, they look at a rendered page or screen,
# decide what to click or type next, take that action, and look again.
#
# This example builds one with [Browser Use](https://docs.browser-use.com/).
# An open-weights model on a [Model API](https://modal.com/docs/guide/model-apis)
# powers the agent. The agent
# drives Chromium inside a Modal Sandbox running in a
# [VM](https://modal.com/docs/guide/sandboxes#runtimes),
# while a small web UI embeds a noVNC desktop so you can watch it work in real-time.

# ## Run the example
#
# The Model API requires a [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
# Create a scoped token in an RBAC-enabled Workspace, grant it access to the
# Environment where you'll run this example, and store it in a Modal
# [Secret](https://modal.com/docs/guide/secrets):
#
# ```bash
# modal workspace proxy-tokens create
# modal workspace proxy-tokens allow wk-... <environment-name>
# modal secret create example-proxy-token \
#   MODAL_PROXY_TOKEN_ID=wk-... MODAL_PROXY_TOKEN_SECRET=ws-...
# ```
#
# To programmatically test the example:
#
# ```bash
# modal run 13_sandboxes/cua/computer_use_vnc.py
# ```
#
# You can also start the interactive UI:
#
# ```bash
# modal serve 13_sandboxes/cua/computer_use_vnc.py
# ```
#
# ## Set up

import asyncio
import json
import subprocess
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

import fastapi
import modal
from fastapi.responses import HTMLResponse

app = modal.App("example-computer-use-vnc")
MINUTES = 60

# We could point Browser Use at a hosted provider like OpenAI or Anthropic using
# your API key. For our purposes, however, we use the open-weights
# [Qwen4 35B A3B](https://modal.com/library/qwen/qwen4-35b-a3b) on a
# [Model API](https://modal.com/docs/guide/model-apis) from Modal. The agent
# authenticates with your Proxy Token instead of an external API key.

ENDPOINT_MODEL = "Qwen/Qwen4-35B-A3B"
ENDPOINT_NAME = "example-qwen4-35b-a3b"
ENDPOINT_WARMUP_TIME = 5 * MINUTES
endpoint_server = modal.Server.from_name(f"ep-{ENDPOINT_NAME}", "Server")
proxy_token_secret = modal.Secret.from_name(
    "example-proxy-token",
    required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
)

VNC_PORT = 6080
PROXY_NAME = "model-proxy"
PROXY_PORT = 8080
PROXY_URL = f"http://{PROXY_NAME}:{PROXY_PORT}"
SESSION_START_TIMEOUT = 2 * MINUTES
SANDBOX_TIMEOUT = 60 * MINUTES

PAGE_PATH = Path(__file__).parent / "computer_use_vnc.html"
PAGE_REMOTE = "/root/computer_use_vnc.html"
RESULT_PREFIX = "__BROWSER_USE_RESULT__="
DESKTOP_READY_PATH = "/tmp/desktop_ready"

# ## Set up a shareable virtual desktop

# By default, Browser Use launches Chromium headless. However, we want to watch the
# browser in real time. In each Sandbox, Xvfb provides a virtual display,
# x11vnc serves it over VNC, and websockify bridges the stream into the noVNC
# page that the UI embeds.

base_image = modal.Image.debian_slim(python_version="3.12")
web_image = base_image.uv_pip_install("fastapi[standard]==0.139.2").add_local_file(
    PAGE_PATH, remote_path=PAGE_REMOTE
)
proxy_image = modal.Image.from_registry("caddy:2.11")
sandbox_image = (
    base_image.apt_install("novnc", "websockify", "x11vnc", "xvfb")
    .uv_pip_install("browser-use==0.13.6", "playwright==1.61.0")
    .run_commands("playwright install --with-deps chromium")
)

SANDBOX_COMMAND = textwrap.dedent(
    """
    set -euo pipefail
    export DISPLAY=:99
    Xvfb :99 -screen 0 1280x720x24 >/tmp/xvfb.log 2>&1 &
    sleep 1
    x11vnc -display :99 -forever -shared -nopw -listen 0.0.0.0 -rfbport 5900 -xkb >/tmp/x11vnc.log 2>&1 &
    websockify --web=/usr/share/novnc/ 6080 localhost:5900 >/tmp/websockify.log 2>&1 &
    exec python -c "$AGENT_SCRIPT"
    """
).strip()

# ## Driving the browser with an agent loop

# The agent loop is the core of the agent. At each step, it looks at the current
# page, picks an action such as click, type, or navigate, and executes it with
# Browser Use. The loop repeats until the model decides the task is done.

AGENT_SCRIPT = textwrap.dedent(
    """
    import asyncio
    import json
    import os
    import time
    import urllib.parse
    import urllib.request
    from pathlib import Path

    from browser_use import Agent, Browser, ChatOpenAI, Tools

    base_url = os.environ["ENDPOINT_BASE_URL"]
    start_page = "data:text/html," + urllib.parse.quote(
        "<body style='margin:0;background:#222;color:#ddd;font:28px system-ui;"
        "display:grid;place-items:center;height:100vh'>Starting desktop...</body>"
    )


    def wait_for_endpoint() -> str:
        deadline = time.monotonic() + int(os.environ["ENDPOINT_WARMUP_TIME"])
        request = urllib.request.Request(f"{base_url}/v1/models")
        while True:
            try:
                with urllib.request.urlopen(request, timeout=5) as response:
                    model_name = json.load(response)["data"][0]["id"]
                if isinstance(model_name, str) and model_name:
                    return model_name
            except Exception:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for the Model API.")
            time.sleep(1)


    async def main() -> None:
        browser = Browser(
            headless=False,
            window_size={"width": 1280, "height": 720},
            chromium_sandbox=False,
            args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
        )
        await browser.start()
        await browser.navigate_to(start_page)
        Path(os.environ["DESKTOP_READY_PATH"]).write_text("1", encoding="utf-8")
        model = await asyncio.to_thread(wait_for_endpoint)
        llm = ChatOpenAI(
            model=model,
            api_key="unused",
            base_url=f"{base_url}/v1",
            reasoning_effort="none",
            reasoning_models=[model],
            timeout=3 * 60,
        )
        agent = Agent(
            task=os.environ["AGENT_TASK"],
            llm=llm,
            tools=Tools(),
            browser=browser,
            use_thinking=False,
            llm_timeout=3 * 60,
        )
        history = await agent.run()
        if not (result := history.final_result()):
            raise SystemExit("Agent stopped without a final result.")
        print(os.environ["RESULT_PREFIX"] + json.dumps(result), flush=True)


    asyncio.run(main())
    """
).strip()

# ## Creating the Model API

# A new Model API takes a moment to get its URL and start answering.
# Startup waits in two places:
# 1. `start_session` waits for a new Model API to register its Server and expose a URL.
# 2. The Sandbox waits until the Model API is ready before starting the agent.


def create_endpoint_if_missing() -> None:
    command = [sys.executable, "-m", "modal", "endpoint"]
    endpoints = json.loads(
        subprocess.check_output([*command, "list", "--json"], text=True)
    )
    if any(endpoint["name"] == ENDPOINT_NAME for endpoint in endpoints):
        print(f"Using existing Endpoint {ENDPOINT_NAME!r}.")
        return
    subprocess.run(
        [
            *command,
            "create",
            "--shared",
            "--name",
            ENDPOINT_NAME,
            "--model",
            ENDPOINT_MODEL,
        ],
        check=True,
    )
    print(f"Created Endpoint {ENDPOINT_NAME!r}.")


async def wait_for_endpoint_url(deadline: float) -> str:
    while True:
        try:
            url = await endpoint_server.get_url.aio()
        except modal.exception.NotFoundError:
            url = None
        if url:
            return url
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Endpoint {ENDPOINT_NAME!r}.")
        await asyncio.sleep(1)


def is_server_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status == 200
    except Exception:
        return False


# ## Running the agent

# A request from the UI creates one Sandbox for one task. Its entrypoint starts
# the virtual desktop, paints Chromium, then runs Browser Use. `start_session`
# waits until the desktop-ready marker exists and the noVNC page responds, then
# returns the Sandbox ID and watch URL.
#
# The browser embeds that URL and polls the status route with the ID. When the
# agent exits, the Sandbox terminates and the status route returns its final
# result. A failed startup terminates the Sandbox before returning the error.
#
# The Proxy Token lives only in a Caddy proxy
# [Sidecar](https://modal.com/docs/guide/sandbox-sidecars) which adds it to
# requests.


@app.function(image=web_image, timeout=SESSION_START_TIMEOUT + 30)
async def start_session(task: str):
    sandbox = None
    try:
        deadline = time.monotonic() + SESSION_START_TIMEOUT
        await asyncio.to_thread(create_endpoint_if_missing)
        endpoint_url = await wait_for_endpoint_url(deadline)
        sidecar_image = await proxy_image.build.aio()
        sandbox = await modal.Sandbox.create.aio(
            "bash",
            "-lc",
            SANDBOX_COMMAND,
            app=app,
            image=sandbox_image,
            runtime="vm",
            env={
                "AGENT_SCRIPT": AGENT_SCRIPT,
                "AGENT_TASK": task,
                "DESKTOP_READY_PATH": DESKTOP_READY_PATH,
                "ENDPOINT_BASE_URL": PROXY_URL,
                "ENDPOINT_WARMUP_TIME": str(ENDPOINT_WARMUP_TIME),
                "RESULT_PREFIX": RESULT_PREFIX,
            },
            encrypted_ports=[VNC_PORT],
            memory=1536,
            timeout=SANDBOX_TIMEOUT,
            readiness_probe=modal.Probe.with_exec("test", "-f", DESKTOP_READY_PATH),
            experimental_options={"vm_sidecar_memory_reserve_mib": 256},
        )
        await sandbox._experimental_sidecars.create.aio(
            "caddy",
            "reverse-proxy",
            "--from",
            f":{PROXY_PORT}",
            "--to",
            endpoint_url,
            "--change-host-header",
            "--header-up",
            "Authorization: Bearer {env.MODAL_PROXY_TOKEN_ID}.{env.MODAL_PROXY_TOKEN_SECRET}",
            name=PROXY_NAME,
            image=sidecar_image,
            secrets=[proxy_token_secret],
            experimental_memory_reserve_consume_mib=256,
        )
        remaining = max(1, int(deadline - time.monotonic()))
        await sandbox.wait_until_ready.aio(timeout=remaining)
        remaining = max(1, int(deadline - time.monotonic()))
        tunnel = (await sandbox.tunnels.aio(timeout=remaining))[VNC_PORT]
        watch_url = (
            f"{tunnel.url.rstrip('/')}/vnc.html?autoconnect=1&resize=scale&reconnect=1"
        )
        while not is_server_up(watch_url):
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for noVNC.")
            await asyncio.sleep(1)
        return {"sandbox_id": sandbox.object_id, "watch_url": watch_url}
    except Exception:
        if sandbox is not None:
            await sandbox.terminate.aio()
        raise


# ## Serve the web UI

# The code below is a simple FastAPI app that serves the web UI and the API.

web_app = fastapi.FastAPI()
sessions = modal.Dict.from_name(
    "example-computer-use-vnc-sessions", create_if_missing=True
)


@web_app.get("/")
async def index():
    return HTMLResponse(Path(PAGE_REMOTE).read_text())


@web_app.post("/api/session")
async def create_session(body: dict):
    task = str(body.get("task", "")).strip()
    if not task:
        raise fastapi.HTTPException(status_code=400, detail="Task must not be empty.")
    try:
        session = await start_session.remote.aio(task)
    except Exception as exc:
        raise fastapi.HTTPException(500, f"Starting Sandbox: {exc}") from exc
    await sessions.put.aio(session["sandbox_id"], True)
    return session


@web_app.get("/api/session/{sandbox_id}")
async def session_status(sandbox_id: str):
    if not await sessions.contains.aio(sandbox_id):
        raise fastapi.HTTPException(404, "Session not found.")
    sandbox = modal.Sandbox.from_id(sandbox_id)
    try:
        status = await sandbox.status.aio()
    except modal.exception.NotFoundError as exc:
        raise fastapi.HTTPException(404, "Session not found.") from exc

    if status.state != modal.types.SandboxState.TERMINATED:
        return {"state": "running"}
    stdout = await sandbox.stdout.read.aio()
    stderr = await sandbox.stderr.read.aio()

    if not status.terminated_with_error:
        result = None
        for line in reversed(stdout.splitlines()):
            if line.startswith(RESULT_PREFIX):
                result = json.loads(line.removeprefix(RESULT_PREFIX))
                break
        if result is None:
            result = "Agent finished without a result."
        return {"state": "succeeded", "result": result}
    message = (stderr or stdout).strip()[-4000:]
    return {
        "state": "failed",
        "result": message or f"Agent stopped: {status.termination_reason_name}.",
    }


@app.function(image=web_image)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    return web_app


# ## Test the session API

# We can test this example programmatically without the web UI.
# The entrypoint below hits `POST /api/session` on the ephemeral web App,
# asserts the Sandbox and noVNC URL came back,
# then waits for `GET /api/session/{id}` to report the agent's result.


@app.local_entrypoint()
def test_session(
    task: str = "Open https://example.com and report the page title in one line.",
):
    url: str | None = web.get_web_url()
    if not url:
        raise RuntimeError("web App has no URL.")
    print(f"web url: {url}")

    payload = json.dumps({"task": task}).encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/session",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(
        request, timeout=SESSION_START_TIMEOUT + 60
    ) as response:
        session = json.loads(response.read().decode())

    sandbox_id = session.get("sandbox_id")
    watch_url = session.get("watch_url")
    if not sandbox_id or not watch_url:
        raise RuntimeError(f"Session response missing fields: {session}")
    print(f"sandbox_id={sandbox_id}")
    print(f"watch_url={watch_url}")

    if not is_server_up(watch_url):
        raise RuntimeError(f"noVNC not reachable at {watch_url}")

    status_url = f"{url.rstrip('/')}/api/session/{sandbox_id}"
    deadline = time.monotonic() + 10 * MINUTES
    while True:
        with urllib.request.urlopen(status_url, timeout=30) as response:
            status = json.loads(response.read().decode())
        if status.get("state") != "running" or time.monotonic() >= deadline:
            break
        time.sleep(5)
    print(f"status={status}")
    modal.Sandbox.from_id(sandbox_id).terminate()
    if status.get("state") != "succeeded":
        raise RuntimeError(f"Session did not succeed: {status}")
    print("session ok")


# ## Cleaning up

# Each Sandbox uses the agent process as its entrypoint, so it stops when the
# task finishes or its timeout expires. Startup failures terminate it
# immediately, and `test_session` terminates the Sandbox after reading its result.
#
# Stop `modal serve` with `Ctrl-C`. The Model API is billed per token and stays
# so later sessions can reuse it. Stop it when you are done:
#
# ```bash
# modal endpoint stop example-qwen4-35b-a3b
# ```
