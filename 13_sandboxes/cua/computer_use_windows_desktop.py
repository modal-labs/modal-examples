# # Watch computer-use agents do office work on Windows
#
# Use a [Windows Sandbox](https://modal.com/docs/guide/sandbox-windows) per agent.
# Agents see screenshots and send mouse and keyboard actions with Sandbox.exec.

import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import modal

app = modal.App("example-computer-use-windows-desktop")
BASE = "modal/base/windows-server:2026-12-03"
IMAGE = "computer-use-windows-desktop:v1"
PORT = 6080
PYTHON = r"C:\Program Files\Python313\python.exe"
DATA = r"C:\ModalDemo"


def powershell(sandbox, script, timeout=60):
    shell = ("powershell.exe", "-NoProfile", "-NonInteractive", "-Command")
    process = sandbox.exec(*shell, script, timeout=timeout)
    out, err = process.stdout.read(), process.stderr.read()
    if process.wait() != 0:
        raise RuntimeError(f"{out}\n{err}")
    return out.strip()


# ## Build a reusable [Named Image](https://modal.com/docs/guide/named-images)

INSTALLERS = (
    r"""
        Invoke-WebRequest -UseBasicParsing https://www.python.org/ftp/python/3.13.9/python-3.13.9-amd64.exe -OutFile "$dir\python.exe"
        $p = Start-Process "$dir\python.exe" -ArgumentList '/quiet InstallAllUsers=1 Include_launcher=0 Include_test=0' -PassThru -Wait
        if ($p.ExitCode -ne 0) { throw "Python installer exited $($p.ExitCode)" }
        & 'C:\Program Files\Python313\python.exe' -m pip install pyautogui mss pillow websockify
        if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
    """,
    r"""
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
    r"""
        Invoke-WebRequest -UseBasicParsing https://downloadarchive.documentfoundation.org/libreoffice/old/25.2.7.2/win/x86_64/LibreOffice_25.2.7.2_Win_x86-64.msi -OutFile "$dir\office.msi"
        $p = Start-Process msiexec.exe -ArgumentList "/i $dir\office.msi /qn /norestart" -PassThru -Wait
        if ($p.ExitCode -notin 0,3010) { throw "LibreOffice installer exited $($p.ExitCode)" }
    """,
)


def build_image():
    base = modal.Image.from_name(BASE)
    builder = modal.Sandbox.create(app=app, image=base, memory=8192, timeout=1200)
    try:
        setup = f"$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; $dir='{DATA}'"
        powershell(builder, f"{setup}; mkdir $dir -Force | Out-Null")
        for script in INSTALLERS:
            powershell(builder, f"{setup}; {script}", timeout=480)
        powershell(builder, rf"Remove-Item {DATA}\*.msi,{DATA}\python.exe -Force")
        image = builder.snapshot_filesystem(ttl=None, timeout=240)
        image.publish(IMAGE)
        return image
    finally:
        builder.terminate()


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


UIA_TASKS = {"expenses.ods", "Downloads"}
UIA = r"""
import ctypes
import uiautomation as auto
ctypes.windll.user32.SetProcessDPIAware()
root = auto.GetForegroundControl()
primary = {'ListItem', 'DataItem', 'Button', 'MenuItem'}
types = primary | set('CheckBox ComboBox Edit Hyperlink RadioButton SplitButton TabItem TreeItem HeaderItem'.split())
lines = []
for item, _ in auto.WalkControl(root, maxDepth=12):
    try:
        kind = item.ControlTypeName.removesuffix('Control')
        if kind not in types or item.IsOffscreen or not item.IsEnabled:
            continue
        name = ' '.join(item.Name.split())[:100]
        r = item.BoundingRectangle
        x, y = (r.left + r.right) // 2, (r.top + r.bottom) // 2
        if (name or kind == 'Edit') and r.left < r.right and r.top < r.bottom and 0 <= x < 1920 and 0 <= y < 1080:
            lines.append((kind not in primary, f'{kind} {name!r}: ({x}, {y})'))
    except (OSError, ValueError):
        continue
    if len(lines) == 120:
        break
print(root.Name, *(line for _, line in sorted(lines, key=lambda pair: pair[0])[:60]), sep='\n')
"""


def screenshot(sandbox):
    process = sandbox.exec(PYTHON, "-c", SCREENSHOT, text=False, timeout=20)
    png = process.stdout.read()
    if process.wait() == 0 and png.startswith(b"\x89PNG"):
        return png
    raise RuntimeError(process.stderr.read().decode(errors="replace"))


def act(sandbox, action, arguments):
    if action == "wait":
        time.sleep(min(float(arguments.get("seconds", 2)), 10))
        return
    if action not in {"click", "move", "scroll", "drag", "type_text", "press_key"}:
        raise ValueError(f"Unknown action: {action!r}")
    process = sandbox.exec(
        PYTHON, "-c", INPUT, json.dumps([action, arguments]), timeout=20
    )
    if process.wait() != 0:
        raise RuntimeError(process.stderr.read())


def create_desktop(image):
    return modal.Sandbox.create(
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        f"$ErrorActionPreference = 'Stop'; Start-Service tvnserver; & '{PYTHON}' -m websockify {PORT} 127.0.0.1:5900",
        app=app,
        image=image,
        memory=4096,
        cpu=2,
        timeout=1200,
        encrypted_ports=[PORT],
        readiness_probe=modal.Probe.with_tcp(PORT),
    )


# ## Watch the agents live
# [Connect Tokens](https://modal.com/docs/guide/sandbox-networking#connecting-to-sandboxes-with-http-and-websockets)
# authorize the WebSocket connection from the view-only localhost page.


def serve_grid(tiles):
    page = """<!doctype html><title>Watch Windows agents</title>
<style>main {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(40rem,100%),1fr));gap:1rem}</style>
<main></main><script type="module">
import RFB from 'https://cdn.jsdelivr.net/gh/novnc/noVNC@v1.6.0/core/rfb.js';
const load = async () => (await fetch('/tiles')).json();
const badges = (await load()).map(tile => {
  const card = document.createElement('article');
  card.innerHTML = '<strong></strong> <span></span><div style="aspect-ratio:16/9"></div>';
  card.firstChild.textContent = tile.name;
  document.querySelector('main').append(card);
  const rfb = new RFB(card.lastChild, tile.url);
  rfb.scaleViewport = rfb.viewOnly = true;
  return card.children[1];
});
setInterval(async () => (await load()).forEach((t, i) => badges[i].textContent = t.status), 1000);
</script>"""

    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            kind, body = ("text/html", page)
            if self.path == "/tiles":
                kind, body = "application/json", json.dumps(tiles)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Viewer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Watch the desktops: http://127.0.0.1:{server.server_port}", flush=True)
    return server


def viewer_socket(sandbox):
    credentials = sandbox.create_connect_token(port=PORT)
    host = urllib.parse.urlsplit(credentials.url).netloc
    query = urllib.parse.urlencode({"_modal_connect_token": credentials.token})
    return f"wss://{host}/websockify?{query}"


# ## Seed work and verify the saved result

RECEIPTS = "Category,Amount\nMeals,46.50\nTaxi,28.00\nSupplies,35.25\n"
MEMO = """Feb 12 / Warehouse rollout
Present: Maya Chen, Luis Ortiz, Priya Rao
Decision: pilot starts March 4 at the south warehouse.
Maya: Send the pilot checklist by Feb 16.
Luis: Confirm scanners by Feb 19.
Priya: Brief shift leads by Feb 21.
"""
RECEIPT = dict(Employee="Maya Chen", Category="Travel", Amount="86.40")
RECEIPT["Receipt ID"] = "TR-1042"
FOLDERS = {
    "Contracts": ("Contract", "docx"),
    "Invoices": ("Invoice", "pdf"),
    "Photos": ("Photo", "jpg"),
}
OFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FORM_URL = "http://127.0.0.1:8765"
FORM = r"""from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qsl
import json

class Form(SimpleHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length'])).decode()
        Path(r'C:\ModalDemo\submission.json').write_text(json.dumps(dict(parse_qsl(body))), encoding='utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.end_headers()
        self.wfile.write(b'<h1>Reimbursement submitted</h1><p>Sent to Finance for review.</p>')

HTTPServer(('127.0.0.1', 8765), lambda *a: Form(*a, directory=r'C:\ModalDemo')).serve_forever()
"""

TASKS = [
    (
        "Calc Expense Report",
        "expenses.ods",
        "Turn the open receipt ledger into an expense report. Use Ctrl+Home, press_key down with count=4, type Total, then Tab, type =SUM(B2:B4), Enter. To format B2:B5: Ctrl+Home, Right, Down, press_key shift+down with count=3, Ctrl+Shift+4. For the chart: Ctrl+Home, press_key shift+down with count=3, Shift+Right, then use Insert > Chart. Click the wizard's Finish button using the UI Automation coordinates. Once the wizard closes and the chart is visible, press Ctrl+S immediately to save. Do not repeat Escape; click a blank cell outside the chart only if you need to leave chart editing.",
    ),
    (
        "Edge Reimbursement",
        "submission.json",
        "Enter Employee, Category, Amount and Receipt ID from the receipt shown next to the form. Click the first input and type just one value per action. Use press_key(tab) to move between fields; do not paste tabs. Press Enter after the last field.",
    ),
    (
        "Explorer Downloads Cleanup",
        "Downloads",
        r"Move the 12 loose files in C:\ModalDemo\Downloads into Contracts, Invoices and Photos, one group at a time. Use the exact UI Automation coordinates to click the first remaining loose file, then press_key shift+down with count=3 to select all four of its group. When four files are selected, cut with Ctrl+X, even if the first row is still focused. Double-click the matching destination folder with click count=2, then Ctrl+V. After the files appear in the folder, return with Alt+Left. Do not repeat a group that is already sorted.",
    ),
    (
        "Writer Meeting Memo",
        "memo.docx",
        'Turn the open warehouse notes into a meeting memo. Use Ctrl+Home, Shift+End, type Warehouse Rollout Memo, then Ctrl+1 for Heading 1. Keep attendees and decision. Use Ctrl+End then {"action":"press_key","key":"ctrl+shift+up","count":3} to select all three action paragraphs. Use Shift+F12 for bullets, Ctrl+B for bold, and Ctrl+S to save.',
    ),
]


def prepare_task(sandbox, task):
    _, output, _ = task
    fs = sandbox.filesystem
    if output in UIA_TASKS:
        process = sandbox.exec(PYTHON, "-m", "pip", "install", "uiautomation==2.0.29")
        if process.wait() != 0:
            raise RuntimeError(process.stderr.read())
    if output.endswith((".ods", ".docx")):
        calc = output.endswith(".ods")
        source = "expenses.csv" if calc else "memo.rtf"
        memo = r"{\rtf1\ansi " + r"\par ".join(MEMO.splitlines()) + "}"
        fs.write_text(RECEIPTS if calc else memo, f"/ModalDemo/{source}")
        powershell(sandbox, rf"mkdir {DATA}\profile\user -Force | Out-Null")
        fs.write_text(
            '<oor:items xmlns:oor="http://openoffice.org/2001/registry"><item oor:path="/org.openoffice.Office.Common/Misc">'
            '<prop oor:name="FirstRun" oor:op="fuse"><value>false</value></prop>'
            '<prop oor:name="ShowTipOfTheDay" oor:op="fuse"><value>false</value></prop>'
            '</item><item oor:path="/org.openoffice.Office.Common/Save/Document">'
            '<prop oor:name="WarnAlienFormat" oor:op="fuse"><value>false</value></prop></item></oor:items>',
            "/ModalDemo/profile/user/registrymodifications.xcu",
        )
        profile = "-env:UserInstallation=file:///C:/ModalDemo/profile"
        extension = output.rsplit(".", 1)[-1]
        convert = f"{profile} --headless --convert-to {extension} --outdir {DATA} {DATA}\\{source}"
        command = f"Start-Process '{OFFICE}' -Wait -PassThru -ArgumentList '{convert}'"
        powershell(sandbox, f"$p={command}; exit $p.ExitCode")
        program, args = OFFICE, f"{profile} --nologo --norestore {DATA}\\{output}"
    elif output == "submission.json":
        receipt = "\n".join(f"{key}: {value}" for key, value in RECEIPT.items())
        fs.write_text(receipt, "/ModalDemo/receipt.txt")
        fields = '<p><label>{0}<br><input name="{0}" required></label></p>'
        inputs = "".join(fields.format(key) for key in RECEIPT)
        fs.write_text(
            '<title>Expense reimbursement</title><body style="font:24px Segoe UI;margin:64px">'
            '<h1>Expense reimbursement</h1><div style="display:flex;gap:100px">'
            f'<form method="post">{inputs}<button>Submit reimbursement</button></form>'
            f"<aside><h2>Receipt</h2><pre>{receipt}</pre></aside></div>",
            "/ModalDemo/index.html",
        )
        fs.write_text(FORM, "/ModalDemo/form.py")
        sandbox.exec(PYTHON, "-u", f"{DATA}\\form.py")
        program, args = EDGE, f"--no-first-run {FORM_URL}"
    else:
        for folder, (prefix, extension) in FOLDERS.items():
            powershell(sandbox, rf"mkdir {DATA}\Downloads\{folder} -Force | Out-Null")
            for i in range(1, 5):
                path = f"/ModalDemo/Downloads/{prefix}-{i}.{extension}"
                fs.write_text(f"Demo attachment {i}\n", path)
        program, args = "explorer.exe", f"{DATA}\\Downloads"
    launch = f"Start-Process '{program}' -WindowStyle Maximized -ArgumentList '{args}'"
    powershell(
        sandbox, f"$ErrorActionPreference='Stop'; $env:SAL_DISABLESKIA='1'; {launch}"
    )


def verify_task(sandbox, task):
    _, output, _ = task
    try:
        fs = sandbox.filesystem
        if output == "submission.json":
            return json.loads(fs.read_text("/ModalDemo/submission.json")) == RECEIPT
        if output == "Downloads":
            actual = powershell(
                sandbox,
                f"Get-ChildItem {DATA}\\Downloads -Recurse -File | Select-Object -Expand FullName",
            )
            expected = {
                f"{DATA}\\Downloads\\{d}\\{p}-{i}.{ext}"
                for d, (p, ext) in FOLDERS.items()
                for i in range(1, 5)
            }
            return set(actual.splitlines()) == expected
        artifact = fs.read_bytes(f"/ModalDemo/{output}")
        with zipfile.ZipFile(io.BytesIO(artifact)) as document:
            if output == "expenses.ods":
                sheet = document.read("content.xml")
                markers = [
                    b"SUM(",
                    b'office:value="109.75"',
                    b'office:value-type="currency"',
                ]
                charts = (p for p in document.namelist() if p.endswith("/content.xml"))
                return all(m in sheet for m in markers) and any(
                    b"chart:class=" in document.read(p) for p in charts
                )
            memo = document.read("word/document.xml")
            required = [b"Warehouse Rollout Memo", b'val="Heading1"']
            required.extend(line.encode() for line in MEMO.splitlines()[1:])
            return (
                memo.count(b"<w:numPr>") == 3
                and memo.count(b"<w:b/>") >= 3
                and all(value in memo for value in required)
            )
    except (modal.exception.SandboxFilesystemNotFoundError, zipfile.BadZipFile):
        return False


# ## Run a screenshot/action loop with a [Model API](https://modal.com/docs/guide/model-apis)
# Store an environment-scoped Proxy Token in the example-proxy-token Secret.

MODEL_APIS = {
    "zai-org/GLM-5.4": "example-glm-5-4",
    "Qwen/Qwen4-35B-A3B": "example-qwen4-35b-a3b",
}
TOKEN_KEYS = ["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]
token_secret = modal.Secret.from_name("example-proxy-token", required_keys=TOKEN_KEYS)


def ask_model(url, model, system, prompt, png):
    image_url = dict(url=f"data:image/png;base64,{base64.b64encode(png).decode()}")
    content = [dict(type="text", text=prompt)]
    content.append(dict(type="image_url", image_url=image_url))
    messages = [dict(role="system", content=system), dict(role="user", content=content)]
    payload = dict(
        model=model, response_format={"type": "json_object"}, messages=messages
    )
    token = ".".join(os.environ[key] for key in TOKEN_KEYS)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(payload).encode(), headers
    )
    for delay in (0, 1, 3):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                reply = json.load(response)["choices"][0]["message"]["content"]
                action = json.loads(reply)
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


@app.function(secrets=[token_secret], timeout=900)
def run_agent(
    sandbox_id: str, task_index: int, model: str, max_steps: int
) -> tuple[bool, int]:
    sandbox = modal.Sandbox.from_id(sandbox_id)
    task = TASKS[task_index]
    name, output, instruction = task
    endpoint = modal.Server.from_name(f"ep-{MODEL_APIS[model]}", "Server")
    for _ in range(60):
        with suppress(modal.exception.NotFoundError):
            if url := endpoint.get_url():
                break
        time.sleep(2)
    else:
        raise TimeoutError("The Model API did not start.")

    system = """Operate a 1920x1080 Windows desktop using screenshots.
Coordinates are pixels from the top left. Return a single JSON object with
one action, its flat arguments, and an optional thought. For example:
{"action":"click","x":512,"y":384}
Actions: click(x,y,button="left",count=1), move(x,y), scroll(x,y,direction,notches=3),
drag(x1,y1,x2,y2), type_text(text), press_key(key,count=1), wait(seconds), done(answer).
Use only the GUI. For listed controls use their exact x,y coordinates. Prefer keyboard shortcuts and finish once the work is saved."""
    notes = []
    for step in range(1, max_steps + 1):
        prompt = f"{name}: {instruction}\nRecent steps:\n" + "\n".join(notes[-10:])
        if output in UIA_TASKS:
            process = sandbox.exec(PYTHON, "-X", "utf8", "-c", UIA, timeout=10)
            visible = process.stdout.read()
            if process.wait() == 0:
                prompt += "\nUI Automation:\n" + visible
        arguments = ask_model(url, model, system, prompt, screenshot(sandbox))
        if arguments is None:
            notes.append("No valid action received. Use the required JSON format.")
            continue
        action = arguments.pop("action")
        thought = arguments.pop("thought", "")
        if isinstance(extra := arguments.pop("arguments", None), dict):
            arguments = {**extra, **arguments}
        if action != "done":
            try:
                act(sandbox, action, arguments)
                notes.append(f"{thought} → {action}({arguments}): OK")
            except (RuntimeError, KeyError, TypeError, ValueError) as error:
                notes.append(f"{action}({arguments}): {error}")
            time.sleep(0.8)
        print(f"{name} step {step}: {notes[-1] if action != 'done' else 'done'}")
        if action in {"done", "press_key", "click"} and verify_task(sandbox, task):
            return True, step
        if action == "done":
            notes.append("The result did not verify. Check and save your work.")
    return verify_task(sandbox, task), max_steps


# Run `modal run computer_use_windows_desktop.py --n 4` and open the localhost URL.


@app.local_entrypoint()
def main(
    n: int = 1,
    model: str = "Qwen/Qwen4-35B-A3B",
    max_steps: int = 45,
    hold: int = 15,
    build_only: bool = False,
):
    if build_only:
        build_image()
        return
    valid_limits = 1 <= n <= len(TASKS) and max_steps > 0 and hold >= 0
    if model not in MODEL_APIS or not valid_limits:
        raise ValueError("Invalid model, desktop count, or limits.")
    name = MODEL_APIS[model]
    cli = [sys.executable, "-m", "modal", "endpoint"]
    endpoints = json.loads(subprocess.check_output([*cli, "list", "--json"]))
    if not any(endpoint["name"] == name for endpoint in endpoints):
        create = [*cli, "create", "--shared", "--name", name, "--model", model]
        subprocess.run(create, check=True)
    image = modal.Image.from_name(IMAGE)
    sandboxes, server = [], None
    try:
        try:
            sandboxes.append(create_desktop(image))
        except modal.exception.NotFoundError:
            image = build_image()
            sandboxes.append(create_desktop(image))

        def boot(_):
            sandboxes.append(create_desktop(image))

        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(boot, range(n - 1)))
            list(pool.map(lambda sb: sb.wait_until_ready(timeout=120), sandboxes))
            tiles = [
                {"name": task[0], "url": viewer_socket(sb), "status": "Ready"}
                for sb, task in zip(sandboxes, TASKS)
            ]
            server = serve_grid(tiles)

            def solve(i):
                sb = sandboxes[i]
                try:
                    prepare_task(sb, TASKS[i])
                    start = time.monotonic()
                    verified, steps = run_agent.remote(
                        sb.object_id, i, model, max_steps
                    )
                except Exception as error:
                    tiles[i]["status"] = "Failed"
                    print(f"{tiles[i]['name']}: Failed: {error}", flush=True)
                    return
                elapsed = time.monotonic() - start
                status = tiles[i]["status"] = "Verified" if verified else "Not verified"
                print(f"{tiles[i]['name']}: {status} ({steps} steps, {elapsed:.1f}s)")

            list(pool.map(solve, range(n)))
        time.sleep(hold)
    finally:
        if server:
            server.shutdown()
            server.server_close()
        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(lambda sb: sb.terminate(), sandboxes))
