# # Hello, world

# If you haven't used Modal before, [set it up](https://modal.com/docs/guide/getting-started) first.

# A Modal [App](https://modal.com/docs/guide/apps) groups the Functions, Servers, and Sandboxes that belong together.
# The `@app.function()` decorator adds a Python function to the App as a Modal [Function](https://modal.com/docs/guide/functions),
# which runs in the cloud when you call it with `.remote()`.
# It's so quick and simple, with the output showing up right in your terminal,
# that it feels like your code is running locally.
# But the `print` in `hello` runs in a container in the cloud, and Modal streams the logs back to you.

import modal

app = modal.App("example-hello-world")


@app.function()
def hello(name: str) -> str:
    print("This runs in the cloud")
    return f"Hello, {name}!"


@app.local_entrypoint()
def main():
    print(hello.remote("world"))


# Run this with:

# ```bash
# modal run hello_world.py
# ```

# Then try changing the code, like swapping `"world"` for your own name, and run it again.
