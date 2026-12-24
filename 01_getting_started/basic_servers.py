# ---
# cmd: ["modal", "serve", "01_getting_started/basic_servers.py"]
# ---

# # Servers: Serve HTTP requests

# A [Server](https://modal.com/docs/guide/servers) runs a web server in the cloud and gives it a URL.
# It works with any server that speaks HTTP.
# Start yours in a method decorated with `@modal.enter()`, and have it listen on `port`.
# This example uses Python's built-in file server.

import subprocess

import modal

app = modal.App("example-basic-servers")


@app.server(port=8000)
class FileServer:
    @modal.enter()
    def start(self):
        subprocess.Popen(["python", "-m", "http.server", "8000"])


# Start the Server and leave it running, then request this example's own source file from a second terminal:

# ```bash
# modal serve basic_servers.py
# modal curl https://your-server-url/basic_servers.py
# ```

# Servers aren't public by default, so requests need a [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
# `modal curl` takes care of that by using your Modal login.
# If you get an error at first, the Server may still be starting, so wait a moment and try again.

# To send a client's requests to the same container when possible, see [affinity routing](https://modal.com/docs/examples/server_affinity).
