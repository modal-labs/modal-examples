# # Build a computer-use agent with a Linux desktop in a Sandbox

# A computer-use agent works a computer the same way a person does:
# it looks at the screen, then clicks, types, drags, and so on.
#
# This example builds a computer-use agent from scratch, using only Modal.
# It has two parts:
#
# - _The computer_ is a Linux desktop in a
#   [Modal Sandbox](https://modal.com/docs/guide/sandboxes). The agent's actions
#   (screenshot, click, scroll, drag, type, press a key) are each one command
#   run with `Sandbox.exec`. They are the same actions you find in other
#   computer-use toolkits, such as Anthropic's
#   [computer use tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool)
#   and the [OSWorld](https://github.com/xlang-ai/OSWorld) benchmark.
#   A Sandbox is a container you define, so the desktop, its applications
#   and its actions are all yours to change.
# - _The agent_ is a loop in a
#   [Modal Function](https://modal.com/docs/guide/functions) that shows a
#   screenshot to a multimodal LLM and runs the action it picks.
#   The LLM runs on a [Model API](https://modal.com/docs/guide/model-apis):
#   Modal serves an open-weight model and you pay per token.
#   Swap in a different model or your own loop and keep the same desktop
#   and actions.

# ## Set up
#
# Requests to a Model API authenticate with a
# [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
# Create one, allow it in the Environment you run this example in,
# and store it in a Modal [Secret](https://modal.com/docs/guide/secrets):
#
# ```bash
# modal workspace proxy-tokens create --name example-computer-use-token
# modal workspace proxy-tokens allow wk-... <environment-name>
# modal secret create example-proxy-token \
#   MODAL_PROXY_TOKEN_ID=wk-... MODAL_PROXY_TOKEN_SECRET=ws-...
# ```
#
# With that done, let's get the imports out of the way
# and define a Modal [App](https://modal.com/docs/guide/apps).

import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import modal

app = modal.App("example-computer-use-linux-desktop")

MINUTES = 60  # seconds

# ## Build a desktop from Linux packages

# A desktop needs a screen and a desktop environment to draw windows on it.
# [Xvfb](https://www.x.org/releases/current/doc/man/man1/Xvfb.1.xhtml) is a screen
# that exists only in memory, and [XFCE](https://xfce.org) is a lightweight
# desktop environment.
#
# The agent needs hands and eyes. `xdotool` sends mouse and keyboard events
# and `scrot` takes screenshots.
#
# So that we can watch, x11vnc and [noVNC](https://novnc.com) serve the screen
# to a browser tab. The agent does not use them.
#
# Last, we install a few applications: a text editor, a terminal, a paint
# program and a web browser. Add or swap in whatever your agent needs.

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        *["xvfb", "xfce4", "dbus-x11", "fonts-dejavu-core"],  # the desktop
        *["xdotool", "scrot"],  # the hands and the eyes
        *["x11vnc", "novnc", "websockify"],  # the live view
        *["mousepad", "xfce4-terminal", "kolourpaint", "firefox-esr"],  # applications
    )
    .run_commands("useradd --create-home agent")  # an ordinary user, not root
)

# The Sandbox's entrypoint starts each piece in turn as that user.
# The viewer comes last, once the desktop is on screen,
# and stays in the foreground to keep the Sandbox alive.

WIDTH, HEIGHT = 1024, 768
VIEWER_PORT = 6080
ENV = {"DISPLAY": ":0"}  # tells every program which screen to use

START_DESKTOP = f"""
set -euo pipefail
cd ~
Xvfb $DISPLAY -screen 0 {WIDTH}x{HEIGHT}x24 -ac -nolisten tcp &
until [ -S /tmp/.X11-unix/X0 ]; do sleep 0.1; done
dbus-launch --exit-with-session startxfce4 &
until xdotool search --onlyvisible --class xfdesktop >/dev/null 2>&1; do sleep 0.5; done
x11vnc -display $DISPLAY -forever -shared -nopw -localhost -rfbport 5900 -quiet &
exec websockify --web /usr/share/novnc {VIEWER_PORT} localhost:5900
"""

# A Sandbox has started as soon as its entrypoint is running, which is before
# the desktop is on screen. A
# [readiness probe](https://modal.com/docs/guide/sandboxes#readiness-probes)
# is a check that Modal runs inside the Sandbox until it passes.
# Ours checks that the viewer's port accepts connections. The viewer is the
# last thing the entrypoint starts, so once `wait_until_ready` returns,
# the whole desktop is up.


def start_desktop() -> modal.Sandbox:
    sandbox = modal.Sandbox.create(
        *["runuser", "-u", "agent", "--", "bash", "-c", START_DESKTOP],
        app=app,
        image=image,
        env=ENV,
        cpu=2,
        memory=4096,
        timeout=30 * MINUTES,
        readiness_probe=modal.Probe.with_tcp(VIEWER_PORT),
    )
    sandbox.wait_until_ready(timeout=3 * MINUTES)
    return sandbox


# ## Watch the desktop from your browser

# A [Connect Token](https://modal.com/docs/guide/sandbox-networking#connecting-to-sandboxes-with-http-and-websockets)
# gives us a private link to a port inside the Sandbox.
# Anyone holding the link can see and control the desktop.
# It works for as long as the Sandbox runs, so open it while the agent is working.


def live_view(sandbox: modal.Sandbox) -> str:
    credentials = sandbox.create_connect_token(port=VIEWER_PORT)
    return (
        f"{credentials.url}/vnc.html?autoconnect=1&resize=scale"
        f"&_modal_connect_token={credentials.token}"
    )


# ## Control the desktop with `Sandbox.exec`

# Every action is one command run inside the Sandbox.
# This is the entire interface between the agent and the computer.
#
# The actions below are a starting point. Add any others you want:
# holding a key down, zooming in on part of the screen, launching an
# application by name, or listing the open windows. Each is a few lines,
# and coding agents are good at working out the `xdotool` details.


def run(sandbox: modal.Sandbox, *command) -> str:
    process = sandbox.exec(*map(str, command))
    output = process.stdout.read()
    if process.wait() != 0:
        raise RuntimeError(f"{command[0]} failed: {process.stderr.read()}")
    return output


def screenshot(sandbox: modal.Sandbox) -> bytes:
    """The screen as PNG bytes."""
    process = sandbox.exec("scrot", "--pointer", "-", text=False)
    return process.stdout.read()


BUTTONS = {"left": 1, "middle": 2, "right": 3}


def click(sandbox: modal.Sandbox, x: int, y: int, button: str = "left", count: int = 1):
    """Click the left, middle or right mouse button at a point. count=2 double-clicks."""
    click_button = ["click", "--repeat", count, BUTTONS[button]]
    run(sandbox, "xdotool", "mousemove", x, y, *click_button)


def move(sandbox: modal.Sandbox, x: int, y: int):
    """Move the mouse to a point without clicking, to hover over it."""
    run(sandbox, "xdotool", "mousemove", x, y)


def scroll(sandbox: modal.Sandbox, x: int, y: int, direction: str, notches: int = 3):
    """Turn the mouse wheel "up" or "down" at a point, a number of notches."""
    wheel = {"up": 4, "down": 5}[direction]
    run(sandbox, "xdotool", "mousemove", x, y, "click", "--repeat", notches, wheel)


def drag(sandbox: modal.Sandbox, x1: int, y1: int, x2: int, y2: int):
    """Press the left mouse button at one point, move to another, and release."""
    press, release = ["mousedown", 1, "sleep", 0.1], ["sleep", 0.1, "mouseup", 1]
    run(sandbox, "xdotool", "mousemove", x1, y1, *press, "mousemove", x2, y2, *release)


def type_text(sandbox: modal.Sandbox, text: str):
    """Type text into the window that has keyboard focus."""
    run(sandbox, "xdotool", "type", "--delay", 1, "--", text)


def press_key(sandbox: modal.Sandbox, key: str):
    """Press a key or shortcut by its xdotool name, like Return, Escape or ctrl+s."""
    run(sandbox, "xdotool", "key", "--", key)


def wait(sandbox: modal.Sandbox, seconds: float = 2):
    """Do nothing for up to ten seconds, while something loads."""
    time.sleep(min(seconds, 10))


# That is already enough to use the computer from a script.
# Here we open the text editor, wait for its window, and type into it.


def scripted_demo(sandbox: modal.Sandbox) -> bytes:
    sandbox.exec("runuser", "-u", "agent", "--", "mousepad")
    run(sandbox, "xdotool", "search", "--sync", "--class", "mousepad")
    time.sleep(1)  # let the window finish drawing

    type_text(sandbox, "Hello from a Modal Sandbox!")
    press_key(sandbox, "ctrl+a")  # select what we typed

    png = screenshot(sandbox)
    assert png.startswith(b"\x89PNG"), "the screenshot is not a PNG"
    run(sandbox, "pkill", "mousepad")  # close the editor without saving
    return png


# ## Show the screen to a multimodal LLM

# The agent needs a model that can read a screenshot.
# We use [DeepSeek V4.1 Flash 1214 Fast](https://modal.com/library/deepseek/deepseek-v4-1-flash-1214-fast)
# via a Model API.
# A screenshot is about 500 tokens. A typical run of the default task
# costs less than a cent.
#
# A Model API lives in an Environment until you stop it,
# so the first run of this example creates one and later runs reuse it.

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast"
ENDPOINT_NAME = "example-deepseek-v4-1-flash-1214-fast"


def create_endpoint_if_missing():
    command = [sys.executable, "-m", "modal", "endpoint"]
    endpoints = json.loads(
        subprocess.check_output([*command, "list", "--json"], text=True)
    )
    if not any(endpoint["name"] == ENDPOINT_NAME for endpoint in endpoints):
        subprocess.run(
            [*command, "create", "--shared", "--name", ENDPOINT_NAME, "--model", MODEL],
            check=True,
        )


# We attach the Secret to the Function that runs the agent,
# which puts the Proxy Token in its environment variables.

proxy_token_secret = modal.Secret.from_name(
    "example-proxy-token",
    required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
)


def proxy_token() -> str:
    return (
        f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}"
    )


# A new Model API takes a moment to get its URL and start answering,
# so we wait until it lists its model.


def wait_for_endpoint() -> str:
    server = modal.Server.from_name(f"ep-{ENDPOINT_NAME}", "Server")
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
    raise TimeoutError(f"Model API {ENDPOINT_NAME!r} is not ready.")


# Model APIs are OpenAI-compatible, so a Chat Completions request
# from the standard library is all the client we need.
# Each request carries the instructions, the task so far, and one screenshot.
# We ask for a JSON object back and retry if the model is busy.


def ask_model(url: str, system: str, prompt: str, png: bytes) -> dict:
    image_url = "data:image/png;base64," + base64.b64encode(png).decode()
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {proxy_token()}",
            "Content-Type": "application/json",
        },
    )
    for delay in (2, 5, 15):
        try:
            with urllib.request.urlopen(request, timeout=3 * MINUTES) as response:
                reply = json.load(response)
            return json.loads(reply["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503):
                raise
            time.sleep(delay)
    raise RuntimeError("The model is busy. Try again in a minute.")


# ## Hand the desktop to an agent

# The agent is a loop: take a screenshot, ask the model for one action,
# run it, repeat. The model's actions are the Python functions we wrote above.
# We describe them in the prompt and look them up by name when it picks one.

ACTIONS: dict[str, Callable] = {
    "click": click,
    "move": move,
    "scroll": scroll,
    "drag": drag,
    "type_text": type_text,
    "press_key": press_key,
    "wait": wait,
}

SYSTEM = f"""You operate a Linux desktop to complete a task.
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

# The model sees only the current screenshot, so its own notes from earlier
# steps are its memory.
#
# The loop runs in a Function with the Proxy Token Secret attached.
# It finds the desktop by the Sandbox's ID and drives it from the outside,
# so the credentials never enter the Sandbox.


@app.function(secrets=[proxy_token_secret], timeout=30 * MINUTES)
def run_agent(sandbox_id: str, task: str, max_steps: int = 50) -> str:
    sandbox = modal.Sandbox.from_id(sandbox_id)
    url = wait_for_endpoint()
    notes: list[str] = []
    for step in range(1, max_steps + 1):
        prompt = f"Task: {task}\n\nYour steps so far:\n" + "\n".join(notes)
        arguments = ask_model(url, SYSTEM, prompt, screenshot(sandbox))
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
        time.sleep(0.25)  # give the screen a moment to change
    return "Ran out of steps."


# ## Put it all together

# We start the desktop, run the scripted demo, and then give the agent a task:
# find the terminal, open it, and run a command.
# Afterwards we check its work ourselves by reading the file it was asked to
# write straight out of the Sandbox.

TASK = "Open a terminal and use it to save the output of `uname -r` to the file /home/agent/kernel.txt"


@app.local_entrypoint()
def main(task: str = TASK):
    output_dir = Path("/tmp/computer-use-linux-desktop")
    output_dir.mkdir(exist_ok=True)
    create_endpoint_if_missing()

    sandbox = start_desktop()
    try:
        print(f"Watch the desktop live:\n{live_view(sandbox)}\n")

        (output_dir / "scripted.png").write_bytes(scripted_demo(sandbox))
        print(f"Typed into the text editor: {output_dir / 'scripted.png'}")

        print(f"\nTask: {task}")
        answer = run_agent.remote(sandbox.object_id, task)
        (output_dir / "agent.png").write_bytes(screenshot(sandbox))
        print(f"\nAgent finished: {answer}\nFinal screen: {output_dir / 'agent.png'}")

        if task == TASK:
            expected = run(sandbox, "uname", "-r")
            written = run(sandbox, "bash", "-c", "cat /home/agent/kernel.txt || true")
            print("Task", "succeeded." if written == expected else "failed.")
    finally:
        sandbox.terminate()


# Run the example:
#
# ```bash
# modal run computer_use_linux_desktop.py
# ```
#
# It prints a link to the live view, then each step the agent takes.

# ## Give the agent a task of your own

# The desktop is a real one, so the agent is not limited to the terminal.
# Pass any task with `--task`. The container image includes the
# [KolourPaint](https://apps.kde.org/kolourpaint/) paint program,
# so you can ask for a drawing and watch it appear in the live view:
#
# ```bash
# modal run computer_use_linux_desktop.py \
#   --task "Open KolourPaint and draw a house: a square with a triangle roof and a door."
# ```

# ## Clean up

# The Sandbox is terminated when the run ends. The Model API is billed per
# token and stays so the next run can reuse it. Stop it when you are done:
#
# ```bash
# modal endpoint stop example-deepseek-v4-1-flash-1214-fast
# ```
