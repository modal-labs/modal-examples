# # Watch eight computer-use agents work on Windows
#
# Give each agent its own [Windows Sandbox](https://modal.com/docs/guide/sandbox-windows)
# and watch them work side by side. The browser is a viewer: the agents see
# screenshots and send mouse and keyboard actions through Sandbox.exec.

import base64
import io
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from xml.etree import ElementTree

import modal

app = modal.App("example-computer-use-windows-desktop")
BASE = "modal/base/windows-server:2026-12-03"
IMAGE = "computer-use-windows-desktop:v1"
PORT = 6080
NOVNC_ZIP = "https://codeload.github.com/novnc/noVNC/zip/refs/tags/v1.6.0"
PYTHON = r"C:\Program Files\Python313\python.exe"
DATA = r"C:\ModalDemo"


def powershell(sandbox, script, timeout=60):
    process = sandbox.exec(
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        script,
        timeout=timeout,
    )
    out, err = process.stdout.read(), process.stderr.read()
    if process.wait() != 0:
        raise RuntimeError(f"{out}\n{err}")
    return out.strip()


# ## Prepare the desktop once
#
# Windows Server already has a virtual display: there is no Xvfb to start.
# Install the demo tools in a Sandbox. The
# [filesystem snapshot](https://modal.com/docs/guide/sandbox-snapshots)
# becomes a reusable [Named Image](https://modal.com/docs/guide/named-images).

INSTALLERS = {
    "Python and viewer dependencies": r"""
        Invoke-WebRequest -UseBasicParsing https://www.python.org/ftp/python/3.13.9/python-3.13.9-amd64.exe -OutFile "$dir\python.exe"
        $p = Start-Process "$dir\python.exe" -ArgumentList '/quiet InstallAllUsers=1 Include_launcher=0 Include_test=0' -PassThru -Wait
        if ($p.ExitCode -ne 0) { throw "Python installer exited $($p.ExitCode)" }
        & 'C:\Program Files\Python313\python.exe' -m pip install pyautogui mss pillow websockify
        if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
    """,
    "TightVNC": r"""
        Invoke-WebRequest -UseBasicParsing https://www.tightvnc.com/download/2.8.85/tightvnc-2.8.85-gpl-setup-64bit.msi -OutFile "$dir\vnc.msi"
        $p = Start-Process msiexec.exe -ArgumentList "/i $dir\vnc.msi /qn /norestart ADDLOCAL=Server SERVER_REGISTER_AS_SERVICE=1 SERVER_ADD_FIREWALL_EXCEPTION=0 SET_USEVNCAUTHENTICATION=1 VALUE_OF_USEVNCAUTHENTICATION=0" -PassThru -Wait
        if ($p.ExitCode -notin 0,3010) { throw "TightVNC installer exited $($p.ExitCode)" }
        Stop-Service tvnserver -ErrorAction SilentlyContinue
        $key = 'HKLM:\SOFTWARE\TightVNC\Server'
        New-Item -Force $key | Out-Null
        New-ItemProperty $key -Name LoopbackOnly -Value 1 -PropertyType DWord -Force | Out-Null
        New-ItemProperty $key -Name AllowLoopback -Value 1 -PropertyType DWord -Force | Out-Null
        New-ItemProperty $key -Name UseVncAuthentication -Value 0 -PropertyType DWord -Force | Out-Null
    """,
    "LibreOffice": r"""
        Invoke-WebRequest -UseBasicParsing https://downloadarchive.documentfoundation.org/libreoffice/old/25.2.7.2/win/x86_64/LibreOffice_25.2.7.2_Win_x86-64.msi -OutFile "$dir\office.msi"
        $p = Start-Process msiexec.exe -ArgumentList "/i $dir\office.msi /qn /norestart" -PassThru -Wait
        if ($p.ExitCode -notin 0,3010) { throw "LibreOffice installer exited $($p.ExitCode)" }
    """,
}


def build_image():
    builder = modal.Sandbox.create(
        app=app, image=modal.Image.from_name(BASE), cpu=4, memory=8192, timeout=1200
    )
    try:
        for label, script in INSTALLERS.items():
            start = time.monotonic()
            powershell(
                builder,
                f"$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; "
                f"$dir = '{DATA}'; New-Item -Force -ItemType Directory $dir | Out-Null; "
                + script,
                timeout=480,
            )
            print(f"Installed {label} in {time.monotonic() - start:.1f}s", flush=True)
        powershell(
            builder, r"Remove-Item C:\ModalDemo\*.msi,C:\ModalDemo\python.exe -Force"
        )
        start = time.monotonic()
        image = builder.snapshot_filesystem(ttl=None, timeout=240)
        image.publish(IMAGE)
        print(f"Published {IMAGE} in {time.monotonic() - start:.1f}s", flush=True)
        return image
    finally:
        builder.terminate()


# ## Give each desktop eyes and hands

SCREENSHOT = r"""
import io, sys
import mss
from PIL import Image
with mss.mss() as sct:
    shot = sct.grab(sct.monitors[1])
    buf = io.BytesIO()
    Image.frombytes('RGB', shot.size, shot.rgb).save(buf, format='PNG')
    sys.stdout.buffer.write(buf.getvalue())
"""

INPUT = r"""
import json, sys
import pyautogui as gui
name, args = json.loads(sys.argv[1])
if name == 'click':
    gui.click(args['x'], args['y'], clicks=args.get('count', 1), button=args.get('button', 'left'))
elif name == 'move':
    gui.moveTo(args['x'], args['y'])
elif name == 'scroll':
    gui.moveTo(args['x'], args['y'])
    gui.scroll(args.get('notches', 3) * (1 if args['direction'] == 'up' else -1))
elif name == 'drag':
    gui.moveTo(args['x1'], args['y1'])
    gui.dragTo(args['x2'], args['y2'], duration=0.4, button='left')
elif name == 'type_text':
    gui.write(args['text'], interval=0.025)
elif name == 'press_key':
    aliases = {'return': 'enter', 'escape': 'esc', 'windows': 'win'}
    for _ in range(args.get('count', 1)):
        gui.hotkey(*(aliases.get(key, key) for key in args['key'].lower().split('+')))
"""


def screenshot(sandbox):
    process = sandbox.exec(PYTHON, "-c", SCREENSHOT, text=False, timeout=20)
    png = process.stdout.read()
    if process.wait() != 0 or not png.startswith(b"\x89PNG"):
        raise RuntimeError(process.stderr.read().decode(errors="replace"))
    return png


def act(sandbox, action, arguments):
    if action == "wait":
        time.sleep(min(float(arguments.get("seconds", 2)), 10))
        return
    if action == "double_click":
        action, arguments = "click", {**arguments, "count": 2}
    if action not in {"click", "move", "scroll", "drag", "type_text", "press_key"}:
        raise ValueError(f"Unknown action: {action!r}")
    process = sandbox.exec(
        PYTHON, "-c", INPUT, json.dumps([action, arguments]), timeout=20
    )
    if process.wait() != 0:
        raise RuntimeError(process.stderr.read())


START = (
    "$ErrorActionPreference = 'Stop'; Start-Service tvnserver; "
    f"& '{PYTHON}' -m websockify {PORT} 127.0.0.1:5900"
)


def create_desktop(image):
    return modal.Sandbox.create(
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        START,
        app=app,
        image=image,
        memory=4096,
        cpu=2,
        timeout=1200,
        encrypted_ports=[PORT],
        readiness_probe=modal.Probe.with_tcp(PORT),
    )


# ## Watch the desktops together
#
# [Connect Tokens](https://modal.com/docs/guide/sandbox-networking#connecting-to-sandboxes-with-http-and-websockets)
# authenticate the browser's WebSocket connections to the viewers. The grid is
# a local, view-only page. Keep it open while the agents are working.

GRID = """<!doctype html>
<meta charset="utf-8">
<title>Windows Sandbox computer use</title>
<style>
body{background:#10141e;color:#f5f7ff;font:16px system-ui;margin:20px}
h1{margin:0 0 16px}#grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
article{background:#1b2230;border-radius:8px;overflow:hidden}
header{display:flex;justify-content:space-between;padding:10px}
.screen{aspect-ratio:16/9;background:#0a0d12}
@media(max-width:1000px){#grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
#grid:has(article:only-child){grid-template-columns:minmax(0,1000px)}
</style>
<h1>Windows Sandbox computer use</h1><main id="grid"></main>
<script type="module">
import RFB from '/novnc/core/rfb.js';
const tiles = await (await fetch('/tiles')).json();
const grid = document.querySelector('#grid');
const statuses = tiles.map(({name, url}) => {
  const card = document.createElement('article');
  card.innerHTML = '<header><strong></strong><span>Connecting</span></header><div class="screen"></div>';
  card.querySelector('strong').textContent = name;
  grid.append(card);
  const badge = card.querySelector('span');
  const rfb = new RFB(card.querySelector('.screen'), url);
  rfb.viewOnly = true;
  rfb.scaleViewport = true;
  rfb.addEventListener('connect', () => badge.dataset.connected = 'yes');
  rfb.addEventListener('disconnect', () => {
    badge.dataset.connected = 'no';
    badge.textContent = 'Disconnected';
  });
  return badge;
});
async function update() {
  const tiles = await (await fetch('/tiles')).json();
  tiles.forEach(({status}, i) => {
    if (statuses[i].dataset.connected === 'yes') statuses[i].textContent = status;
  });
}
setInterval(update, 1500);
setTimeout(update, 500);
</script>
"""


def viewer_socket(sandbox):
    credentials = sandbox.create_connect_token(port=PORT)
    host = urllib.parse.urlsplit(credentials.url).netloc
    query = urllib.parse.urlencode({"_modal_connect_token": credentials.token})
    return f"wss://{host}/websockify?{query}"


def serve_grid(tiles):
    with urllib.request.urlopen(NOVNC_ZIP, timeout=30) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    assets = {
        name.partition("/")[2]: archive.read(name)
        for name in archive.namelist()
        if name.endswith(".js")
    }

    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                kind, body = "text/html", GRID.encode()
            elif self.path == "/tiles":
                kind, body = "application/json", json.dumps(tiles).encode()
            elif self.path.startswith("/novnc/") and self.path[7:] in assets:
                kind, body = "text/javascript", assets[self.path[7:]]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Viewer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Watch the desktops: http://127.0.0.1:{server.server_port}", flush=True)
    return server


# ## Give each agent a Windows task
#
# LibreOffice installs without a Microsoft account. Give each Sandbox a fresh
# LibreOffice profile without first-run prompts and open a native ODF file
# before the agent starts. Verify the saved files independently of the model.

OFFICE = r"C:\Program Files\LibreOffice\program"
OFFICE_PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry">
  <item oor:path="/org.openoffice.Office.Common/Misc">
    <prop oor:name="FirstRun" oor:op="fuse"><value>false</value></prop>
    <prop oor:name="ShowTipOfTheDay" oor:op="fuse"><value>false</value></prop>
  </item>
  <item oor:path="/org.openoffice.Office.Impress/Misc/NewDoc">
    <prop oor:name="AutoPilot" oor:op="fuse"><value>false</value></prop>
  </item>
</oor:items>
"""
ODF = {
    "ods": (
        "spreadsheet",
        '<table:table table:name="Sheet1">'
        '<table:table-row><table:table-cell office:value-type="float" office:value="10"><text:p>10</text:p></table:table-cell></table:table-row>'
        '<table:table-row><table:table-cell office:value-type="float" office:value="20"><text:p>20</text:p></table:table-cell></table:table-row>'
        "</table:table>",
    ),
    "odt": ("text", "<text:p/>"),
    "odp": (
        "presentation",
        '<draw:page draw:name="Slide"><draw:frame svg:x="2cm" svg:y="3cm" svg:width="20cm" svg:height="3cm">'
        "<draw:text-box><text:p>Draft title</text:p></draw:text-box></draw:frame></draw:page>",
    ),
}


def odf_document(extension):
    kind, content = ODF[extension]
    prefix = "urn:oasis:names:tc:opendocument:xmlns"
    mime = f"application/vnd.oasis.opendocument.{kind}"
    xml = (
        f'<office:document-content xmlns:office="{prefix}:office:1.0" xmlns:table="{prefix}:table:1.0" '
        f'xmlns:text="{prefix}:text:1.0" xmlns:draw="{prefix}:drawing:1.0" '
        f'xmlns:svg="{prefix}:svg-compatible:1.0" office:version="1.3" '
        f'xmlns:style="{prefix}:style:1.0">'
        f"<office:body><office:{kind}>{content}</office:{kind}></office:body></office:document-content>"
    )
    manifest = (
        f'<manifest:manifest xmlns:manifest="{prefix}:manifest:1.0" manifest:version="1.3">'
        f'<manifest:file-entry manifest:full-path="/" manifest:media-type="{mime}" manifest:version="1.3"/>'
        '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
        "</manifest:manifest>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("mimetype", mime)
        archive.writestr("content.xml", xml)
        archive.writestr("META-INF/manifest.xml", manifest)
    return buffer.getvalue()


TASKS = [
    (
        "Notepad",
        ("notepad.exe", r"C:\ModalDemo\note.txt"),
        "Type 'Hello from Notepad' into the open document and press Ctrl+S.",
        "note.txt",
        "Hello from Notepad",
    ),
    (
        "Paint",
        ("mspaint.exe", r"C:\ModalDemo\paint.png"),
        "Choose a blue color, drag on the open white canvas to draw a thick blue line or rectangle, then press Ctrl+S.",
        "paint.png",
        "",
    ),
    (
        "File Explorer",
        ("explorer.exe", r"C:\ModalDemo"),
        "Rename the only file, input, to windows-demo. Press Ctrl+A to select the file, F2 to rename it, type windows-demo, then press Enter. Leave the hidden .txt extension as-is.",
        "windows-demo.txt",
        "Windows Sandbox",
    ),
    (
        "Edge",
        (
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "--no-first-run file:///C:/ModalDemo/input.html",
        ),
        r"Press Ctrl+S in Edge. In the Save As dialog press Alt+N to focus the filename, Ctrl+A, type C:\ModalDemo\edge.html, then press Enter.",
        "edge.html",
        "Windows Sandbox",
    ),
    (
        "Calculator",
        ("calc.exe", ""),
        "With Calculator focused, type 123*45= using the keyboard, then press Ctrl+C to copy the result.",
        "",
        "5535",
    ),
    (
        "Calc",
        (f"{OFFICE}\\soffice.exe", "--calc"),
        "In the open spreadsheet, press Ctrl+Home, Down twice, type =SUM(A1:A2), press Enter, then Ctrl+S. A1 and A2 already contain 10 and 20.",
        "sheet.ods",
        "SUM",
    ),
    (
        "Writer",
        (f"{OFFICE}\\soffice.exe", "--writer"),
        "Type 'Windows Sandbox report' into the open document and press Ctrl+S.",
        "report.odt",
        "Windows Sandbox report",
    ),
    (
        "Impress",
        (f"{OFFICE}\\soffice.exe", "--impress"),
        "Double-click inside the text box that says 'Draft title', press Ctrl+A while editing its text, type 'Windows on Modal', then press Ctrl+S.",
        "slide.odp",
        "Windows on Modal",
    ),
]


def prepare_task(sandbox, task):
    name, (program, arguments), _, filename, _ = task
    extension = filename.rsplit(".", 1)[-1]
    environment = ""
    if extension in ODF:
        powershell(
            sandbox,
            r"New-Item -Force -ItemType Directory C:\ModalDemo\profile\user | Out-Null",
        )
        sandbox.filesystem.write_text(
            OFFICE_PROFILE, "/ModalDemo/profile/user/registrymodifications.xcu"
        )
        sandbox.filesystem.write_bytes(
            odf_document(extension), f"/ModalDemo/{filename}"
        )
        arguments = (
            "-env:UserInstallation=file:///C:/ModalDemo/profile --nologo --norestore "
            f"{arguments} {DATA}\\{filename}"
        )
        # Use software rendering on the Windows Sandbox's virtual display.
        environment = "$env:SAL_DISABLESKIA = '1'; "
    elif name == "Notepad":
        sandbox.filesystem.write_text("", "/ModalDemo/note.txt")
    elif name == "File Explorer":
        sandbox.filesystem.write_text("Windows Sandbox", "/ModalDemo/input.txt")
    elif name == "Edge":
        sandbox.filesystem.write_text(
            "<title>Windows Sandbox</title><h1>Windows Sandbox</h1>",
            "/ModalDemo/input.html",
        )
    elif name == "Paint":
        process = sandbox.exec(
            PYTHON,
            "-c",
            "from PIL import Image; import sys; Image.new('RGB', (640, 360), 'white').save(sys.argv[1])",
            f"{DATA}\\{filename}",
            timeout=20,
        )
        if process.wait() != 0:
            raise RuntimeError(process.stderr.read())
    argument_list = f" -ArgumentList '{arguments}'" if arguments else ""
    powershell(
        sandbox,
        "$ErrorActionPreference = 'Stop'; "
        f"{environment}"
        f"Start-Process -FilePath '{program}' -WindowStyle Maximized{argument_list}",
    )


def verify_task(sandbox, task):
    _, _, _, filename, expected = task
    if not filename:
        return expected in powershell(sandbox, "Get-Clipboard").replace(",", "")
    if filename.endswith(".png"):
        code = (
            "from PIL import Image; import sys; "
            "im=Image.open(sys.argv[1]).convert('RGB'); "
            "print(sum(b > 150 and b > r + 40 and b > g + 20 for r,g,b in im.getdata()) > 100)"
        )
        process = sandbox.exec(PYTHON, "-c", code, f"{DATA}\\{filename}", timeout=15)
        return process.wait() == 0 and process.stdout.read().strip() == "True"
    try:
        if filename.rsplit(".", 1)[-1] in ODF:
            data = sandbox.filesystem.read_bytes(f"/ModalDemo/{filename}")
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                content = archive.read("content.xml")
            if filename.endswith(".ods"):
                root = ElementTree.fromstring(content)
                ns = "urn:oasis:names:tc:opendocument:xmlns"
                return any(
                    expected in cell.attrib.get(f"{{{ns}:table:1.0}}formula", "")
                    and cell.attrib.get(f"{{{ns}:office:1.0}}value") == "30"
                    for cell in root.iter(f"{{{ns}:table:1.0}}table-cell")
                )
            return expected.encode() in content
        content = sandbox.filesystem.read_text(f"/ModalDemo/{filename}")
    except modal.exception.SandboxFilesystemNotFoundError:
        return False
    return expected in content


# ## Reuse the model and run one agent per desktop
#
# The [Model API](https://modal.com/docs/guide/model-apis) serves the model outside
# the Windows Sandboxes. Run each loop in a Modal Function. Give the Function
# a [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth) allowed in
# your Environment, stored in a Secret named example-proxy-token with keys
# MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET.

MODEL_APIS = {
    "zai-org/GLM-5.4": "example-glm-5-4",
    "Qwen/Qwen4-35B-A3B": "example-qwen4-35b-a3b",
}
TOKEN_KEYS = ["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]
if token := os.environ.get("MODAL_MODEL_PROXY_TOKEN"):
    token_id, token_secret_value = token.split(".", 1)
    token_secret = modal.Secret.from_dict(
        dict(zip(TOKEN_KEYS, [token_id, token_secret_value]))
    )
else:
    token_secret = modal.Secret.from_name(
        "example-proxy-token", required_keys=TOKEN_KEYS
    )


def create_endpoint_if_missing(model):
    name = MODEL_APIS[model]
    cli = [sys.executable, "-m", "modal", "endpoint"]
    endpoints = json.loads(subprocess.check_output([*cli, "list", "--json"], text=True))
    if not any(endpoint["name"] == name for endpoint in endpoints):
        subprocess.run(
            [*cli, "create", "--shared", "--name", name, "--model", model],
            check=True,
        )


def ask_model(url, model, system, prompt, png):
    screenshot_url = "data:image/png;base64," + base64.b64encode(png).decode()
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": screenshot_url}},
                ],
            },
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ[TOKEN_KEYS[0]]}.{os.environ[TOKEN_KEYS[1]]}",
            "Content-Type": "application/json",
        },
    )
    for delay in (2, 5, 15, 30):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                reply = json.load(response)
                return json.loads(reply["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503):
                raise
            time.sleep(delay)
    raise RuntimeError("The model is busy. Try again in a minute.")


@app.function(secrets=[token_secret], timeout=900)
def run_agent(
    sandbox_id: str, task_index: int, model: str, max_steps: int
) -> tuple[bool, int]:
    sandbox = modal.Sandbox.from_id(sandbox_id)
    task = TASKS[task_index]
    name, _, instruction, _, _ = task
    endpoint = modal.Server.from_name(f"ep-{MODEL_APIS[model]}", "Server")
    for _ in range(60):
        try:
            if url := endpoint.get_url():
                break
        except modal.exception.NotFoundError:
            pass
        time.sleep(2)
    else:
        raise TimeoutError("The Model API did not start.")

    notes = []
    for step in range(1, max_steps + 1):
        png = screenshot(sandbox)
        width, height = struct.unpack(">II", png[16:24])
        system = f"""Operate a Windows desktop using a {width}x{height} screenshot.
Use coordinates in screenshot pixels, from the top left. Reply with a single
JSON object, with "action", any arguments, and optionally a short "thought".
For example, {{"action": "click", "x": 500, "y": 300}}.
Available actions (arguments in parentheses):
click(x, y, button="left", count=1), double_click(x, y), move(x, y),
scroll(x, y, direction, notches=3), drag(x1, y1, x2, y2), type_text(text),
press_key(key, count=1), wait(seconds), done().
Use hotkeys like ctrl+s or enter. Use the GUI, never a shell. Prefer keyboard
shortcuts and use full paths in dialogs. Finish only after the task is complete."""
        arguments = ask_model(
            url,
            model,
            system,
            f"{name}: {instruction}\nRecent actions:\n" + "\n".join(notes[-10:]),
            png,
        )
        action = arguments.pop("action", "")
        arguments.pop("thought", None)
        if action != "done":
            try:
                act(sandbox, action, arguments)
                notes.append(f"{action}({arguments}): OK")
            except (RuntimeError, KeyError, TypeError, ValueError) as error:
                notes.append(f"{action}({arguments}): {error}")
            time.sleep(0.8)
        print(f"{name} step {step}: {notes[-1] if action != 'done' else 'done'}")
        if action == "done" or action == "press_key":
            if verify_task(sandbox, task):
                return True, step
            if action == "done":
                notes.append(
                    "The requested result did not verify. Check and save your work."
                )
    return verify_task(sandbox, task), max_steps


# ## Run the demo
#
# Start with one desktop, or run eight in parallel:
#
# modal run computer_use_windows_desktop.py --n 8
#
# Select a Model API with `--model zai-org/GLM-5.4` or
# `--model Qwen/Qwen4-35B-A3B`.
#
# Open the localhost URL printed by the script. Keep this terminal running:
# the Sandboxes are terminated when the demo exits.


@app.local_entrypoint()
def main(
    n: int = 1,
    model: str = "Qwen/Qwen4-35B-A3B",
    max_steps: int = 24,
    hold: int = 15,
    build_only: bool = False,
):
    if model not in MODEL_APIS:
        raise ValueError(f"Choose a model: {', '.join(MODEL_APIS)}")
    if not 1 <= n <= len(TASKS) or max_steps < 1 or hold < 0:
        raise ValueError(
            "Use 1–8 desktops, a positive max-steps, and a nonnegative hold."
        )
    sandboxes = []
    server = None
    try:
        if build_only:
            build_image()
            return

        image = modal.Image.from_name(IMAGE)
        start = time.monotonic()
        try:
            first = create_desktop(image)
        except modal.exception.NotFoundError:
            image = build_image()
            start = time.monotonic()
            first = create_desktop(image)
        sandboxes.append(first)

        def boot(entry):
            index, task = entry
            if index == 0:
                sandbox = first
            else:
                sandbox = create_desktop(image)
                sandboxes.append(sandbox)
            sandbox.wait_until_ready(timeout=120)
            print(f"{task[0]} ready after {time.monotonic() - start:.1f}s", flush=True)
            return sandbox, task

        with ThreadPoolExecutor(max_workers=n) as pool:
            desktops = list(pool.map(boot, enumerate(TASKS[:n])))

        tiles = [
            {"name": task[0], "url": viewer_socket(sandbox), "status": "Ready"}
            for sandbox, task in desktops
        ]
        server = serve_grid(tiles)
        create_endpoint_if_missing(model)
        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(lambda entry: prepare_task(*entry), desktops))

        print(f"Running {n} desktop tasks with {model}", flush=True)
        agents_started = time.monotonic()

        def solve(entry):
            index, (sandbox, task) = entry
            tile = tiles[index]
            tile["status"] = "Working"
            started = time.monotonic()
            try:
                verified, steps = run_agent.remote(
                    sandbox.object_id, index, model, max_steps
                )
                tile["status"] = "Verified" if verified else "Not verified"
                elapsed = time.monotonic() - started
                print(
                    f"{task[0]}: {tile['status']} ({steps} steps, {elapsed:.1f}s)",
                    flush=True,
                )
            except Exception as error:
                tile["status"] = "Failed"
                print(f"{task[0]}: {error}", flush=True)

        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(solve, enumerate(desktops)))
        print(f"Agent wall time: {time.monotonic() - agents_started:.1f}s", flush=True)
        time.sleep(hold)
    finally:
        if server:
            server.shutdown()
            server.server_close()
        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(lambda sandbox: sandbox.terminate(), sandboxes))
