# # Pass credentials to containers with Secrets

# Applications usually require some sort of credentials; e.g., an API key, a database password, etc.
# To avoid hard-coding credentials in code or the container image,
# use [Modal Secrets](https://modal.com/docs/guide/secrets) to expose them as environment variables.

import os

import modal

app = modal.App("example-basic-secrets")

# ## Create a Secret

# Create a Secret via the [dashboard](https://modal.com/secrets) or the CLI:

# ```bash
# modal secret create example-secret GREETING=hello
# ```

# ## Read a Secret's value

# Once created, simply attach the Secret by name.

secret = modal.Secret.from_name("example-secret")


@app.function(secrets=[secret])
def greet():
    return os.environ["GREETING"]


# ## Override a Secret's value

# Secrets are applied in order, so with two that set the same key, the value is that of the latter.

override = modal.Secret.from_dict({"GREETING": "hi"})


@app.function(secrets=[secret, override])
def greet_with_override():
    return os.environ["GREETING"]


@app.local_entrypoint()
def main():
    print("greeting 1:", greet.remote())
    print("greeting 2:", greet_with_override.remote())
