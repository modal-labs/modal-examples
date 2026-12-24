# # Secrets: Pass credentials

# Keep API keys and passwords out of your code by saving them in a [Secret](https://modal.com/docs/guide/secrets).
# You can give a Secret to Modal primitives such as Functions, Servers, and Sandboxes,
# and your code reads it as environment variables.

# Create the Secret once, from the command line or in the [dashboard](https://modal.com/secrets):

# ```bash
# modal secret create example-secret GREETING=hello
# ```

import os

import modal

app = modal.App("example-basic-secrets")
secret = modal.Secret.from_name("example-secret")


@app.function(secrets=[secret])
def greet() -> str:
    return os.environ["GREETING"]


@app.local_entrypoint()
def main():
    print(greet.remote())


# Run this with:

# ```bash
# modal run basic_secrets.py
# ```
