# ---
# cmd: ["uv", "run", "--script", "01_getting_started/basic_sandboxes.py"]
# pytest: false
# ---

# # Sandboxes: Run untrusted code

# A [Sandbox](https://modal.com/docs/guide/sandboxes) is a container that your program creates while it's running,
# so that you can run commands in it.
# This is different from a [Function](https://modal.com/docs/guide/functions),
# which you define ahead of time and call with inputs.

# Use a Sandbox to run code that you don't trust, like code written by an LLM.
# This one has no network access, and stops the code if it runs for more than five seconds.

# /// script
# requires-python = ">=3.12"
# dependencies = ["modal~=1.7.1"]
# ///

import modal

untrusted_code = "print(sum(range(10)))"

app = modal.App.lookup("example-basic-sandboxes", create_if_missing=True)
sandbox = modal.Sandbox.create(app=app, block_network=True)

process = sandbox.exec("python", "-c", untrusted_code, timeout=5)
print(process.stdout.read())  # 45

sandbox.terminate()

# The script runs on your machine, and [`uv`](https://docs.astral.sh/uv/) installs what it needs:

# ```bash
# uv run --script basic_sandboxes.py
# ```
