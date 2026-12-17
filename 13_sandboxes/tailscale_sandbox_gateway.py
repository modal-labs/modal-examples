# ---
# cmd: ["python", "13_sandboxes/tailscale_sandbox_gateway.py"]
# lambda-test: false  # missing-tailnet
# pytest: false
# extraKeywords:
#   page: ["tailscale", "tailnet", "vpn", "private network", "private service"]
# ---

# # Access Tailscale services from Sandboxes

# Sandboxes often run untrusted code that needs access to a private service.
# This example gives the Sandbox access to one HTTPS service on a
# [Tailscale](https://tailscale.com) network without putting credentials in
# the Sandbox:

# ```text
# Sandbox → Modal egress adds a Proxy Token → gateway Server → tailnet service
# ```

# The gateway is the only Modal workload that joins the tailnet. The Sandbox
# makes ordinary HTTPS requests to the gateway, and an
# [Outbound Policy](https://modal.com/docs/guide/outbound-policies) injects
# the gateway's Proxy Token outside the Sandbox.

# Because the Outbound Policy must inspect HTTPS requests to add headers, this
# pattern is not end-to-end encrypted between the Sandbox process and the
# tailnet service. Use it when Modal and the gateway are trusted parts of your
# security boundary.

# ## Configure Tailscale and Modal

# Use the same Modal workspace and environment throughout. In the Tailscale
# admin console, create a tag such as `tag:modal-gateway` in your tailnet
# policy file and allow it to reach the target service. Then create a federated
# identity with:

# - issuer `https://oidc.modal.com`
# - audience `oidc.modal.com`
# - subject `modal:workspace_id:<workspace-id>:environment_name:<environment-name>:*`
# - scope `auth_keys`
# - tag `tag:modal-gateway`
# - custom claim `environment_id` set to the ID shown by `modal environment list`

# Create a Proxy Token and store it in a Modal Secret named
# `example-proxy-token`:

# ```bash
# modal workspace proxy-tokens create
# modal workspace proxy-tokens allow wk-... <environment-name>
# modal secret create example-proxy-token \
#   MODAL_PROXY_TOKEN_ID=wk-... MODAL_PROXY_TOKEN_SECRET=ws-...
# ```

import os
import subprocess
import tempfile
import textwrap
from pathlib import Path
from urllib.parse import urlparse

import modal

MINUTES = 60  # seconds
PORT = 8000
CADDY_VERSION = "2.11.1"
CADDY_SHA256 = "bf12715e562f096b121a54306d54cf3919a8e35415160d9a16b372883ec87f4f"
TAILSCALE_TAG = "tag:modal-gateway"
TAILSCALE_VERSION = "1.102.4"
TAILSCALE_SHA256 = "50748df1045e60b5b695f19f4c56b0da36c019948b440fb456b6584a50f0d8b9"
TAILSCALE_CLIENT_ID = os.environ.get("TAILSCALE_CLIENT_ID", "")
TAILSCALE_TARGET_ORIGIN = os.environ.get("TAILSCALE_TARGET_ORIGIN", "").rstrip("/")

missing = []
if not TAILSCALE_CLIENT_ID:
    missing.append("TAILSCALE_CLIENT_ID")
if not TAILSCALE_TARGET_ORIGIN:
    missing.append("TAILSCALE_TARGET_ORIGIN")
if missing:
    raise SystemExit(f"set {', '.join(missing)} before running this example")

parsed_target = urlparse(TAILSCALE_TARGET_ORIGIN)
if (
    parsed_target.scheme != "https"
    or not parsed_target.hostname
    or parsed_target.path not in ("", "/")
    or parsed_target.params
    or parsed_target.query
    or parsed_target.fragment
):
    raise SystemExit(
        "TAILSCALE_TARGET_ORIGIN must be an HTTPS origin, such as https://machine.tailnet.ts.net"
    )

# ## Install Tailscale and Caddy

# Download pinned releases and verify their checksums before installing them.

gateway_image = modal.Image.debian_slim(python_version="3.12").apt_install(
    "ca-certificates", "curl"
)
gateway_image = gateway_image.run_commands(
    f"curl -fsSL https://pkgs.tailscale.com/stable/tailscale_{TAILSCALE_VERSION}_amd64.tgz -o /tmp/tailscale.tgz",
    f"echo '{TAILSCALE_SHA256}  /tmp/tailscale.tgz' | sha256sum -c -",
    "tar -xzf /tmp/tailscale.tgz -C /opt",
    f"ln -s /opt/tailscale_{TAILSCALE_VERSION}_amd64/tailscale /usr/local/bin/tailscale",
    f"ln -s /opt/tailscale_{TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/tailscaled",
    f"curl -fsSL https://github.com/caddyserver/caddy/releases/download/v{CADDY_VERSION}/caddy_{CADDY_VERSION}_linux_amd64.tar.gz -o /tmp/caddy.tgz",
    f"echo '{CADDY_SHA256}  /tmp/caddy.tgz' | sha256sum -c -",
    "tar -xzf /tmp/caddy.tgz -C /usr/local/bin caddy",
    "rm /tmp/caddy.tgz /tmp/tailscale.tgz",
)

# ## Join the tailnet

# Modal Servers receive an identity token as `MODAL_IDENTITY_TOKEN_FILE` or
# `MODAL_IDENTITY_TOKEN`. We pass the token to Tailscale through a file so the
# token never appears in the process list, and remove the environment variable
# before starting `tailscaled` so no child process inherits it.


def identity_token_file() -> tuple[str, str | None]:
    token = os.environ.pop("MODAL_IDENTITY_TOKEN", None)
    if token_file := os.environ.get("MODAL_IDENTITY_TOKEN_FILE"):
        return token_file, None
    if token is None:
        raise RuntimeError("Modal did not provide an identity token")

    fd, path = tempfile.mkstemp()  # mode 0600
    with os.fdopen(fd, "w") as file:
        file.write(token)
    return path, path


def start_tailscale() -> subprocess.Popen:
    token_file, cleanup_file = identity_token_file()
    tailscaled = subprocess.Popen(
        [
            "tailscaled",
            "--tun=userspace-networking",
            "--state=mem:",
            "--outbound-http-proxy-listen=127.0.0.1:1080",
        ]
    )
    hostname = f"modal-gateway-{os.environ.get('MODAL_TASK_ID', 'server').lower()}"
    command = [
        "tailscale",
        "up",
        f"--client-id={os.environ['TAILSCALE_CLIENT_ID']}?ephemeral=true&preauthorized=true",
        f"--id-token=file:{token_file}",
        f"--advertise-tags={TAILSCALE_TAG}",
        f"--hostname={hostname}",
        "--timeout=30s",
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=35, check=False
        )
        if result.returncode != 0:
            error = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"`tailscale up` failed: {error}")
    except Exception:
        tailscaled.terminate()
        raise
    finally:
        if cleanup_file:
            os.unlink(cleanup_file)
    return tailscaled


# ## Run the gateway

# `tailscaled` exposes an outbound HTTP proxy on port 1080. Caddy reverse
# proxies requests through it to the configured tailnet origin. Before
# forwarding, Caddy removes Modal's Proxy Token headers; before responding, it
# replaces any upstream `X-Tailscale-Gateway` header with its own marker.

CADDYFILE = """
{
    admin off
    auto_https off
}

:__PORT__ {
    reverse_proxy __TARGET__ {
        header_up -Modal-Key
        header_up -Modal-Secret
        header_down X-Tailscale-Gateway proxied
        transport http {
            network_proxy url http://127.0.0.1:1080
        }
    }
}
"""


def write_caddyfile() -> str:
    config = CADDYFILE.replace("__PORT__", str(PORT)).replace(
        "__TARGET__", os.environ["TAILSCALE_TARGET_ORIGIN"].rstrip("/")
    )
    path = Path("/tmp/Caddyfile")
    path.write_text(config)
    return str(path)


gateway_app = modal.App("example-tailscale-sandbox-gateway")


@gateway_app.server(
    image=gateway_image,
    env={
        "TAILSCALE_CLIENT_ID": TAILSCALE_CLIENT_ID,
        "TAILSCALE_TARGET_ORIGIN": TAILSCALE_TARGET_ORIGIN,
    },
    port=PORT,
    min_containers=0,
    max_containers=1,
    startup_timeout=2 * MINUTES,
)
class Gateway:
    @modal.enter()
    def start(self):
        self.tailscaled = start_tailscale()
        self.caddy = subprocess.Popen(["caddy", "run", "--config", write_caddyfile()])

    @modal.exit()
    def stop(self):
        self.caddy.terminate()
        subprocess.run(["tailscale", "logout"], capture_output=True, check=False)
        self.tailscaled.terminate()


# ## Create the Sandbox

# The Outbound Policy allows HTTPS only to the gateway. On requests to that
# host, Modal injects the Proxy Token outside the Sandbox. All other outbound
# traffic is blocked.

if modal.is_local():
    app = modal.App.lookup(
        "example-tailscale-sandbox-gateway-client", create_if_missing=True
    )
    proxy_token_secret = modal.Secret.from_name(
        "example-proxy-token",
        required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
    )

    with modal.enable_output():
        gateway_app.deploy()
        sandbox_image = modal.Image.debian_slim(python_version="3.12").build(app)

    gateway_url = Gateway.get_url()  # type: ignore
    if not gateway_url:
        raise RuntimeError("gateway Server did not publish a URL")
    gateway_host = urlparse(gateway_url).hostname
    print(f"Gateway URL: {gateway_url}")

    outbound_policy = modal.OutboundPolicy(
        allow_tls_decryption=True,
        routes=[
            modal.OutboundRoute.https(
                domains=[gateway_host],
                header_replacements=[
                    {
                        "secret": proxy_token_secret,
                        "headers": {
                            "Modal-Key": "$MODAL_PROXY_TOKEN_ID",
                            "Modal-Secret": "$MODAL_PROXY_TOKEN_SECRET",
                        },
                    }
                ],
            ),
            modal.OutboundRoute.any().block(),
        ],
    )

    sandbox = modal.Sandbox.create(
        app=app,
        image=sandbox_image,
        outbound_policy=outbound_policy,
        timeout=5 * MINUTES,
    )
    print(f"Sandbox ID: {sandbox.object_id}")

# ## Verify the boundary

# The untrusted code makes no authentication headers itself. It checks that the
# gateway answered, that public HTTPS is blocked, and that no Proxy Token keys
# are present in its environment. The first requests can receive a 503 while
# the scaled-to-zero Server starts, so the code retries those responses.

if modal.is_local():
    UNTRUSTED_CODE = textwrap.dedent(
        f"""
        import os
        import time
        import urllib.error
        import urllib.request

        url = {gateway_url!r}
        deadline = time.time() + 2 * 60
        while True:
            try:
                response = urllib.request.urlopen(url, timeout=15)
            except urllib.error.HTTPError as error:
                response = error

            status = response.status
            gateway_header = response.headers.get("x-tailscale-gateway")
            body = response.read(300).decode("utf-8", errors="replace")
            if gateway_header == "proxied":
                print("gateway status:", status)
                print("gateway header:", gateway_header)
                print("response body:", body)
                break
            if status not in (502, 503, 504) or time.time() > deadline:
                raise RuntimeError(f"gateway did not start: status {{status}}")
            time.sleep(2)

        leaked = [key for key in os.environ if key.startswith("MODAL_PROXY_TOKEN")]
        print("Proxy Token keys in environment:", leaked)
        assert not leaked

        try:
            urllib.request.urlopen("https://example.com", timeout=10)
        except Exception as exc:
            print("public HTTPS: blocked:", type(exc).__name__)
        else:
            raise AssertionError("public HTTPS was not blocked")
        """
    )

    try:
        process = sandbox.exec("python", "-c", UNTRUSTED_CODE)
        for line in process.stdout:
            print(line, end="")
        if process.wait() != 0:
            raise RuntimeError(process.stderr.read())
    finally:
        sandbox.terminate()
