# ---
# lambda-test: false  # missing-tailnet
# ---

# # Connect Modal Functions to a Tailscale network

# [Tailscale](https://tailscale.com) connects machines into a private network,
# called a tailnet. This example joins a Modal Function to a tailnet with
# [workload identity federation](https://tailscale.com/docs/features/workload-identity-federation),
# so there is no Tailscale auth key to store or rotate.

# ## Configure Tailscale

# In the Tailscale admin console, create a tag such as `tag:modal-example` in
# your tailnet policy file. Then create a federated identity with:

# - issuer `https://oidc.modal.com`
# - audience `oidc.modal.com`
# - subject `modal:workspace_id:<workspace-id>:environment_name:<environment-name>:*`
# - scope `auth_keys`
# - tag `tag:modal-example`
# - custom claim `environment_id` set to the ID shown by `modal environment list`

# Your Workspace ID is available in Modal's
# [OIDC guide](https://modal.com/docs/guide/oidc-integration). The federated
# identity's Client ID is not a secret. Pass it to this example as
# `TAILSCALE_CLIENT_ID`.

import json
import os
import subprocess
import tempfile

import modal

TAILSCALE_TAG = "tag:modal-example"
TAILSCALE_VERSION = "1.102.4"
TAILSCALE_SHA256 = "50748df1045e60b5b695f19f4c56b0da36c019948b440fb456b6584a50f0d8b9"

# ## Install Tailscale

# Download a pinned release and verify its checksum before installing it.

image = modal.Image.debian_slim(python_version="3.12").apt_install(
    "ca-certificates", "curl"
)
image = image.run_commands(
    f"curl -fsSL https://pkgs.tailscale.com/stable/tailscale_{TAILSCALE_VERSION}_amd64.tgz -o /tmp/tailscale.tgz",
    f"echo '{TAILSCALE_SHA256}  /tmp/tailscale.tgz' | sha256sum -c -",
    "tar -xzf /tmp/tailscale.tgz -C /opt",
    f"ln -s /opt/tailscale_{TAILSCALE_VERSION}_amd64/tailscale /usr/local/bin/tailscale",
    f"ln -s /opt/tailscale_{TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/tailscaled",
    "rm /tmp/tailscale.tgz",
)

app = modal.App("example-modal-tailscale", image=image)

# ## Join the tailnet

# Modal Functions receive an identity token as `MODAL_IDENTITY_TOKEN_FILE` or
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


def start_tailscale(client_id: str) -> subprocess.Popen:
    token_file, cleanup_file = identity_token_file()
    tailscaled = subprocess.Popen(
        [
            "tailscaled",
            "--tun=userspace-networking",
            "--state=mem:",
            "--socks5-server=127.0.0.1:1080",
            "--outbound-http-proxy-listen=127.0.0.1:1080",
        ]
    )
    hostname = f"modal-{os.environ.get('MODAL_TASK_ID', 'function').lower()}"
    command = [
        "tailscale",
        "up",
        f"--client-id={client_id}?ephemeral=true&preauthorized=true",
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


# Nodes are ephemeral, but logging out removes them promptly when the Function
# exits.


def stop_tailscale(tailscaled: subprocess.Popen):
    subprocess.run(["tailscale", "logout"], capture_output=True, check=False)
    tailscaled.terminate()
    try:
        tailscaled.wait(timeout=10)
    except subprocess.TimeoutExpired:
        tailscaled.kill()


@app.function(timeout=120)
def join_tailnet(client_id: str, test_url: str = ""):
    tailscaled = start_tailscale(client_id)
    try:
        status = json.loads(
            subprocess.check_output(["tailscale", "status", "--json"], text=True)
        )
        self_status = status["Self"]
        addresses = ", ".join(self_status.get("TailscaleIPs", []))
        print(f"joined tailnet as {self_status['DNSName'].rstrip('.')} at {addresses}")

        if test_url:
            result = subprocess.run(
                [
                    "curl",
                    "-fsS",
                    "--proxy",
                    "http://127.0.0.1:1080",
                    "-o",
                    "/dev/null",
                    "-w",
                    "%{http_code}\n",
                    test_url,
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(f"request to {test_url} failed: {result.stderr}")
            print(f"request to {test_url} returned HTTP {result.stdout.strip()}")
    finally:
        stop_tailscale(tailscaled)


# Run the example with your federated identity's Client ID:

# ```bash
# TAILSCALE_CLIENT_ID=<client-id> modal run 10_integrations/tailscale/modal_tailscale.py
# ```

# To test connectivity to a service on your tailnet, also set
# `TAILSCALE_TEST_URL`, for example to `https://machine.your-tailnet.ts.net`.


@app.local_entrypoint()
def main():
    client_id = os.environ.get("TAILSCALE_CLIENT_ID", "")
    if not client_id:
        raise ValueError(
            "set TAILSCALE_CLIENT_ID to the federated identity's Client ID"
        )
    join_tailnet.remote(client_id, os.environ.get("TAILSCALE_TEST_URL", ""))
