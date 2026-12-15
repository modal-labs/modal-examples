# # Build a computer-use agent with a Windows desktop in a Sandbox

# A [Windows Sandbox](https://modal.com/docs/guide/sandbox-windows) runs the desktop.
# A [Modal Function](https://modal.com/docs/guide/functions) sends screenshots to a
# [Model API](https://modal.com/docs/guide/model-apis) and runs its chosen actions.

# ## Set up
#
# Create a [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth),
# allow it in your Environment, and store it in a [Secret](https://modal.com/docs/guide/secrets):
#
# ```bash
# modal workspace proxy-tokens create
# modal workspace proxy-tokens allow wk-... <environment-name>
# modal secret create example-proxy-token \
#   MODAL_PROXY_TOKEN_ID=wk-... MODAL_PROXY_TOKEN_SECRET=ws-...
# ```

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

import modal

app = modal.App("example-computer-use-windows-desktop")

MINUTES = 60  # seconds

# ## Build a desktop from a Windows Image

# The base Image has a 1920×1080 desktop. Install tooling once and publish a
# [filesystem snapshot](https://modal.com/docs/guide/sandbox-windows#customizing-the-image).
# PyAutoGUI sends input and MSS captures screenshots for the agent.
# TightVNC and [noVNC](https://novnc.com) let us watch independently.

BASE = "modal/base/windows-server:2026-12-03"
IMAGE = "computer-use-windows-terminal:v1"
PYTHON = r"C:\Program Files\Python313\python.exe"
DATA = r"C:\ModalDemo"
POWERSHELL = ("powershell.exe", "-NoProfile", "-NonInteractive", "-Command")
NOVNC_VERSION = "1.6.0"
NOVNC_SHA256 = "1d0b3b60fd49a344482ef9fbe7d79a433024aaa5542e43ade7e7f211bba2ae47"

INSTALL = rf"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dir = '{DATA}'
Invoke-WebRequest -UseBasicParsing https://www.python.org/ftp/python/3.13.9/python-3.13.9-amd64.exe -OutFile "$dir\python.exe"
$p = Start-Process "$dir\python.exe" -ArgumentList '/quiet InstallAllUsers=1 Include_launcher=0 Include_test=0' -PassThru -Wait
if ($p.ExitCode -ne 0) {{ throw "Python installer exited $($p.ExitCode)" }}
& '{PYTHON}' -m pip install pyautogui mss pillow websockify
if ($LASTEXITCODE -ne 0) {{ throw 'pip install failed' }}
Invoke-WebRequest -UseBasicParsing https://www.tightvnc.com/download/2.8.85/tightvnc-2.8.85-gpl-setup-64bit.msi -OutFile "$dir\vnc.msi"
$args = "/i $dir\vnc.msi /qn /norestart ADDLOCAL=Server SERVER_REGISTER_AS_SERVICE=1 SERVER_ADD_FIREWALL_EXCEPTION=0 SET_USEVNCAUTHENTICATION=1 VALUE_OF_USEVNCAUTHENTICATION=0"
$p = Start-Process msiexec.exe -ArgumentList $args -PassThru -Wait
if ($p.ExitCode -notin 0,3010) {{ throw "TightVNC installer exited $($p.ExitCode)" }}
Stop-Service tvnserver -ErrorAction SilentlyContinue
$key = 'HKLM:\SOFTWARE\TightVNC\Server'
New-Item -Force $key | Out-Null
New-ItemProperty $key -Name LoopbackOnly -Value 1 -PropertyType DWord -Force | Out-Null
New-ItemProperty $key -Name AllowLoopback -Value 1 -PropertyType DWord -Force | Out-Null
New-ItemProperty $key -Name UseVncAuthentication -Value 0 -PropertyType DWord -Force | Out-Null
Expand-Archive "$dir\novnc.zip" -DestinationPath $dir
Remove-Item "$dir\python.exe","$dir\vnc.msi","$dir\novnc.zip"
"""


def build_image() -> modal.Image:
    url = f"https://codeload.github.com/novnc/noVNC/zip/refs/tags/v{NOVNC_VERSION}"
    with urllib.request.urlopen(url, timeout=30) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != NOVNC_SHA256:
        raise RuntimeError("Unexpected noVNC archive checksum")
    builder = modal.Sandbox.create(
        app=app, image=modal.Image.from_name(BASE), memory=8192, timeout=20 * MINUTES
    )
    try:
        run(builder, *POWERSHELL, f"New-Item -ItemType Directory -Force '{DATA}'")
        builder.filesystem.write_bytes(archive, "/ModalDemo/novnc.zip")
        run(builder, *POWERSHELL, INSTALL, timeout=8 * MINUTES)
        image = builder.snapshot_filesystem(timeout=4 * MINUTES, ttl=None)
        image.publish(IMAGE)
        return image
    finally:
        builder.terminate()


WIDTH, HEIGHT = 1920, 1080
VIEWER_PORT = 6080
START_DESKTOP = rf"""
$ErrorActionPreference = 'Stop'
Start-Service tvnserver
& '{PYTHON}' -m websockify --web '{DATA}\noVNC-{NOVNC_VERSION}' {VIEWER_PORT} 127.0.0.1:5900
"""

# A [readiness probe](https://modal.com/docs/guide/sandboxes#readiness-probes) waits for the viewer.


def start_desktop() -> modal.Sandbox:
    try:
        sandbox = create_desktop(modal.Image.from_name(IMAGE))
    except modal.exception.NotFoundError:
        sandbox = create_desktop(build_image())
    try:
        sandbox.wait_until_ready(timeout=3 * MINUTES)
    except BaseException:
        sandbox.terminate()
        raise
    return sandbox


def create_desktop(image: modal.Image) -> modal.Sandbox:
    return modal.Sandbox.create(
        *POWERSHELL,
        START_DESKTOP,
        app=app,
        image=image,
        cpu=2,
        memory=8192,
        timeout=30 * MINUTES,
        readiness_probe=modal.Probe.with_tcp(VIEWER_PORT),
    )


# ## Watch the desktop from your browser

# A [Connect Token](https://modal.com/docs/guide/sandbox-networking#connecting-to-sandboxes-with-http-and-websockets)
# gives anyone holding the link access to the desktop while the Sandbox runs.
# The browser opens in view-only mode; keep the link private.


def live_view(sandbox: modal.Sandbox) -> str:
    credentials = sandbox.create_connect_token(port=VIEWER_PORT)
    auth = {"_modal_connect_token": credentials.token}
    path = f"websockify?{urllib.parse.urlencode(auth)}"
    query = urllib.parse.urlencode(
        dict(autoconnect=1, resize="scale", view_only=1, path=path, **auth)
    )
    return f"{credentials.url.rstrip('/')}/vnc.html?{query}"


# ## Control the desktop with `Sandbox.exec`


def run(sandbox: modal.Sandbox, *command: str, timeout: int = 30) -> str:
    process = sandbox.exec(*command, timeout=timeout)
    output = process.stdout.read()
    if process.wait() != 0:
        raise RuntimeError(f"{command[0]} failed: {process.stderr.read()}")
    return output


def screenshot(sandbox: modal.Sandbox) -> bytes:
    """The screen as PNG bytes."""
    script = """
import io, sys
import mss
from PIL import Image
with mss.MSS() as sct:
    shot = sct.grab(sct.monitors[1])
png = io.BytesIO()
Image.frombytes('RGB', shot.size, shot.rgb).save(png, format='PNG')
sys.stdout.buffer.write(png.getvalue())
"""
    process = sandbox.exec(PYTHON, "-c", script, text=False, timeout=20)
    png = process.stdout.read()
    if process.wait() != 0 or not png.startswith(b"\x89PNG"):
        raise RuntimeError(process.stderr.read().decode(errors="replace"))
    return png


def pyautogui(sandbox: modal.Sandbox, script: str, args: tuple = ()):
    prelude = "import json, sys, pyautogui as gui\nargs = json.loads(sys.argv[1])\n"
    run(sandbox, PYTHON, "-c", prelude + script, json.dumps(args))


def click(sandbox: modal.Sandbox, x: int, y: int, button: str = "left", count: int = 1):
    """Click the left, middle or right mouse button at a point. count=2 double-clicks."""
    script = "x, y, count, button = args\ngui.click(x, y, clicks=count, button=button)"
    pyautogui(sandbox, script, (x, y, count, button))


def move(sandbox: modal.Sandbox, x: int, y: int):
    """Move the mouse to a point without clicking, to hover over it."""
    pyautogui(sandbox, "gui.moveTo(*args)", (x, y))


def scroll(sandbox: modal.Sandbox, x: int, y: int, direction: str, notches: int = 3):
    """Turn the mouse wheel "up" or "down" at a point, a number of notches."""
    clicks = {"up": notches, "down": -notches}[direction]
    pyautogui(sandbox, "gui.moveTo(*args[:2]); gui.scroll(args[2])", (x, y, clicks))


def drag(sandbox: modal.Sandbox, x1: int, y1: int, x2: int, y2: int):
    """Press the left mouse button at one point, move to another, and release."""
    script = "gui.moveTo(*args[0]); gui.dragTo(*args[1], duration=0.4, button='left')"
    pyautogui(sandbox, script, ((x1, y1), (x2, y2)))


def type_text(sandbox: modal.Sandbox, text: str):
    """Type text using the US keyboard layout into the window with focus."""
    pyautogui(sandbox, "gui.write(args[0], interval=0.025)", (text,))


def press_key(sandbox: modal.Sandbox, key: str):
    """Press a key or shortcut, like enter, esc, win, or ctrl+s."""
    aliases = {"return": "enter", "escape": "esc", "windows": "win"}
    keys = tuple(aliases.get(k, k) for k in key.lower().split("+"))
    pyautogui(sandbox, "gui.hotkey(*args)", keys)


def wait(sandbox: modal.Sandbox, seconds: float = 2):
    """Do nothing for up to ten seconds, while something loads."""
    time.sleep(max(0, min(seconds, 10)))


# Try the actions without a model: open Notepad and type into it.


def scripted_demo(sandbox: modal.Sandbox) -> bytes:
    run(sandbox, *POWERSHELL, "Start-Process notepad.exe")
    try:
        pyautogui(
            sandbox,
            """
import time
for _ in range(40):
    if 'notepad' in (gui.getActiveWindowTitle() or '').lower():
        break
    time.sleep(0.25)
else:
    raise RuntimeError('Notepad did not open')
""",
        )
        type_text(sandbox, "Hello from a Modal Sandbox!")
        press_key(sandbox, "ctrl+a")
        return screenshot(sandbox)
    finally:
        cleanup = "Stop-Process -Name notepad -ErrorAction SilentlyContinue"
        run(sandbox, *POWERSHELL, cleanup)


# ## Show the screen to a multimodal LLM

MODEL_APIS = {
    "zai-org/GLM-5.4": "example-glm-5-4",
    "moonshotai/Kimi-K3.1-Pro": "example-kimi-k3-1-pro",
    "Qwen/Qwen4-35B-A3B": "example-qwen4-35b-a3b",
}
MODEL = "zai-org/GLM-5.4"


def create_endpoint_if_missing(model: str):
    name = MODEL_APIS[model]
    command = [sys.executable, "-m", "modal", "endpoint"]
    endpoints = json.loads(
        subprocess.check_output([*command, "list", "--json"], text=True)
    )
    if not any(endpoint["name"] == name for endpoint in endpoints):
        subprocess.run(
            [*command, "create", "--shared", "--name", name, "--model", model],
            check=True,
        )


proxy_token_secret = modal.Secret.from_name(
    "example-proxy-token",
    required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
)


def proxy_token() -> str:
    return ".".join(
        os.environ[key] for key in ("MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET")
    )


def wait_for_endpoint(model: str) -> str:
    name = MODEL_APIS[model]
    server = modal.Server.from_name(f"ep-{name}", "Server")
    headers = {"Authorization": f"Bearer {proxy_token()}"}
    deadline = time.monotonic() + 5 * MINUTES
    while time.monotonic() < deadline:
        try:
            if url := server.get_url():
                request = urllib.request.Request(f"{url}/v1/models", headers=headers)
                with urllib.request.urlopen(request, timeout=10):
                    return url
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):  # waiting will not fix a rejected token
                raise PermissionError("The Model API rejected the Proxy Token.")
        except (modal.exception.NotFoundError, urllib.error.URLError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Model API {name!r} is not ready.")


# Each OpenAI-compatible request sends instructions, recent actions, and a screenshot.


def ask_model(url: str, model: str, system: str, prompt: str, png: bytes) -> dict:
    image_url = "data:image/png;base64," + base64.b64encode(png).decode()
    content = [
        dict(type="text", text=prompt),
        dict(type="image_url", image_url={"url": image_url}),
    ]
    messages = [dict(role="system", content=system), dict(role="user", content=content)]
    payload = dict(model=model, messages=messages)
    payload["response_format"] = {"type": "json_object"}
    headers = {
        "Authorization": f"Bearer {proxy_token()}",
        "Content-Type": "application/json",
    }
    data = json.dumps(payload).encode()
    request = urllib.request.Request(f"{url}/v1/chat/completions", data, headers)
    for delay in (0, 2, 5):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(request, timeout=3 * MINUTES) as response:
                reply = json.load(response)
            action = json.loads(reply["choices"][0]["message"]["content"])
            if isinstance(action, dict) and isinstance(action.get("action"), str):
                return action
            raise ValueError("Expected an action object")
        except (KeyError, IndexError, TypeError, ValueError):
            content[0]["text"] = prompt + "\nReturn exactly one JSON action object."
            request.data = json.dumps(payload).encode()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503):
                raise
        except TimeoutError:
            pass
    return {}


# ## Hand the desktop to an agent

ACTIONS: dict[str, Callable] = {
    "click": click,
    "move": move,
    "scroll": scroll,
    "drag": drag,
    "type_text": type_text,
    "press_key": press_key,
    "wait": wait,
}

SYSTEM = f"""You operate a Windows desktop to complete a task using only its GUI.
Each turn you get a screenshot of the screen, which is {WIDTH}x{HEIGHT} pixels.
Give positions in pixels from the top-left corner of the screenshot.

Reply with one JSON object and nothing else, holding your thought,
the name of one action, and that action's arguments:
{{"thought": "<what you see and what you will do next>", "action": "click", "x": 512, "y": 384}}

Actions:
- click(x: int, y: int, button: str = "left", count: int = 1) - {click.__doc__}
- move(x: int, y: int) - {move.__doc__}
- scroll(x: int, y: int, direction: str, notches: int = 3) - {scroll.__doc__}
- drag(x1: int, y1: int, x2: int, y2: int) - {drag.__doc__}
- type_text(text: str) - {type_text.__doc__}
- press_key(key: str) - {press_key.__doc__}
- wait(seconds: float = 2) - {wait.__doc__}
- done(answer: str) - Finish, once the screenshot shows the task is complete.

Take one action per turn. You only see the current screen and your earlier thoughts."""


@app.function(secrets=[proxy_token_secret], timeout=30 * MINUTES)
def run_agent(sandbox_id: str, task: str, model: str, max_steps: int = 50) -> str:
    sandbox = modal.Sandbox.from_id(sandbox_id)
    url = wait_for_endpoint(model)
    notes: list[str] = []
    for step in range(1, max_steps + 1):
        prompt = f"Task: {task}\n\nYour recent steps:\n" + "\n".join(notes[-10:])
        arguments = ask_model(url, model, SYSTEM, prompt, screenshot(sandbox))
        if not arguments:
            notes.append("No valid action received. Use the required JSON format.")
            continue
        thought, action = arguments.pop("thought", ""), arguments.pop("action", None)
        print(f"{step:>2}. {thought}\n    {action}({arguments})")

        if action == "done":
            return arguments.get("answer", "")
        try:
            ACTIONS[action](sandbox, **arguments)
            result = "ok"
        except Exception as error:  # tell the model, so it can try something else
            result = f"error: {error!r}"
        notes.append(f"{step}. {thought} -> {action}({arguments}): {result}")
        time.sleep(2)  # give the screen a moment to change
    return "Ran out of steps."


# ## Put it all together

# We run the scripted demo, then ask the agent to use Command Prompt.
# We verify its work by comparing the saved file to a fresh `ver` command.

VERSION_FILE = "/ModalDemo/windows-version.txt"
TASK = rf"Open Command Prompt and use it to save the output of `ver` to the file {DATA}\windows-version.txt"


def verify_version(sandbox: modal.Sandbox) -> bool:
    expected = run(sandbox, "cmd.exe", "/d", "/c", "ver").strip()
    try:
        written = sandbox.filesystem.read_text(VERSION_FILE).strip()
    except modal.exception.SandboxFilesystemNotFoundError:
        return False
    return bool(expected) and written == expected


@app.local_entrypoint()
def main(task: str = TASK, model: str = MODEL):
    if model not in MODEL_APIS:
        raise ValueError(f"Choose a model from: {', '.join(MODEL_APIS)}")
    output_dir = Path.home() / "computer-use-windows-desktop"
    output_dir.mkdir(exist_ok=True)
    create_endpoint_if_missing(model)

    sandbox = start_desktop()
    try:
        print(f"Watch the desktop live:\n{live_view(sandbox)}\n")

        (output_dir / "scripted.png").write_bytes(scripted_demo(sandbox))
        print(f"Typed into the text editor: {output_dir / 'scripted.png'}")

        print(f"\nTask: {task}")
        answer = run_agent.remote(sandbox.object_id, task, model)
        (output_dir / "agent.png").write_bytes(screenshot(sandbox))
        print(f"\nAgent finished: {answer}\nFinal screen: {output_dir / 'agent.png'}")

        if task == TASK:
            print("Task", "succeeded." if verify_version(sandbox) else "failed.")
    finally:
        sandbox.terminate()


# ```bash
# modal run computer_use_windows_desktop.py
# ```

# ## Give the agent a task of your own

# Use `--task` to give the agent another goal, and `--model` to change models:
#
# ```bash
# modal run computer_use_windows_desktop.py \
#   --task "Open Paint and draw a house: a square with a triangle roof and a door."
# ```

# ## Clean up

# The Sandbox terminates automatically. Stop the reusable Model API when done:
#
# ```bash
# modal endpoint stop example-glm-5-4
# ```
