# # Deploy your own LLM inference server

# For LLM inference on Modal, we recommend starting with
# [Model APIs](https://modal.com/docs/examples/llm_inference_quickstart).
# You pay per token and Modal manages capacity. If you need dedicated GPUs,
# control over scaling, or your own fine-tuned weights, try
# [Endpoints](https://modal.com/docs/examples/llm_endpoint).
# Modal optimizes the inference engine for you in both cases.
#
# Run your own [inference server](https://modal.com/docs/guide/servers)
# if you need a model outside the [Model Library](https://modal.com/library)
# or want to customize the engine's settings. If you already have an Endpoint,
# you can [copy its generated `serve.py`](https://modal.com/docs/guide/endpoints#view-the-generated-source)
# into your own App and start there.
#
# We'll serve Qwen4 with [SGLang](https://docs.sglang.io/) on a single B200
# GPU using a configuration optimized for low latency.

# ## Set up

# [`uv`](https://docs.astral.sh/uv/) installs the Modal and OpenAI clients
# on your machine.
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["modal==1.7.1", "openai==2.54.0"]
# ///

# We pin the [Qwen4-35B-A3B FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
# and the SGLang image. A [Volume](https://modal.com/docs/guide/volumes)
# stores the weights, compiled kernels, and FlashInfer tuning results
# so new containers can reuse them.

import os
import subprocess
import uuid
from time import monotonic, sleep

import modal

app = modal.App("example-llm-serving")
port = 8000
model = "Qwen/Qwen4-35B-A3B-FP8"
revision = "96ea0a8503cae69ab63ba4710bce595e50d2998e"

cache = modal.Volume.from_name(
    "example-sglang-weights", version=2, create_if_missing=True
)
image = (
    modal.Image.from_registry(
        "lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd"
    )
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/cache",
            "HF_XET_HIGH_PERFORMANCE": "1",  # Let Xet use all CPU cores for downloads.
            "SGLANG_CACHE_DIR": "/cache/sglang-b200",
            "SGLANG_JIT_CACHE_DIR": "/cache/sglang-b200/jit",
        }
    )
)

# ## Configure SGLang

# We use a 4-bit KV cache to reduce GPU memory usage and accommodate more
# concurrent requests. We also enable
# [speculative decoding](https://modal.com/docs/guide/high-performance-llm-inference)
# to reduce the time between tokens.
#
# These settings are specific to Qwen4 on a B200. See the
# [Qwen4 recipe in the SGLang Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B#hw=b200&variant=35b-a3b&quant=fp8&strategy=mtp)
# for more options and benchmark any changes on your own workload.

server_args = [
    f"--model-path={model}",
    f"--revision={revision}",
    "--host=0.0.0.0",
    f"--port={port}",
    "--trust-remote-code",
    "--reasoning-parser=qwen4",
    "--tool-call-parser=qwen4",
    "--chunked-prefill-size=8192",
    "--kv-cache-dtype=fp4_e4m3_block16",
    "--linear-attn-decode-backend=flashinfer",
    "--linear-attn-prefill-backend=flashinfer",
    "--mamba-ssm-dtype=bfloat16",
    "--qsa-indexer-dtype=bfloat16",
    "--no-ple-offload-embedding",
    "--max-running-requests=256",
    "--mem-fraction-static=0.85",
    "--speculative-algorithm=NEXTN",
    "--speculative-eagle-topk=1",
    "--speculative-num-draft-tokens=4",
    "--speculative-num-steps=3",
]

# ## Start and warm up the server

# Modal waits for `@modal.enter()` to finish before routing traffic to a
# container. We wait for SGLang's health check to pass, then send a short
# request to warm up the model before serving the first user request.


def warm_up(process):
    import requests

    base_url = f"http://127.0.0.1:{port}"
    deadline = monotonic() + 15 * 60
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"SGLang exited with code {process.returncode}")
        try:
            if requests.get(f"{base_url}/health", timeout=5).ok:
                break
        except (requests.ConnectionError, requests.Timeout):
            pass
        sleep(2)
    else:
        raise TimeoutError("SGLang did not become healthy")

    requests.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Hello!"}],
            "reasoning_effort": "none",
            "max_tokens": 16,
        },
        timeout=30,
    ).raise_for_status()


@app.server(
    image=image,
    gpu="B200",
    cpu=8,
    memory=192 * 1024,
    volumes={"/cache": cache},
    port=port,
    target_concurrency=48,
    startup_timeout=20 * 60,
    exit_grace_period=30,
)
class ModelServer:
    @modal.enter()
    def start(self):
        self.process = subprocess.Popen(["sglang", "serve", *server_args])
        warm_up(self.process)

    @modal.exit()
    def stop(self):
        self.process.terminate()


# ## Stream a conversation

# We'll stream two replies with the OpenAI client. Servers require a
# [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth) by default.
# Use a token with access to your Environment or create one below.
# Export its ID and secret in the shell where you'll run the client.
#
# ```bash
# modal workspace proxy-tokens create --name example-llm-server
# export MODAL_PROXY_TOKEN_ID=wk-... MODAL_PROXY_TOKEN_SECRET=ws-...
# ```
#
# If your Workspace uses [RBAC](https://modal.com/docs/guide/rbac#proxy-tokens),
# grant the token access to your Environment with
# `modal workspace proxy-tokens allow "$MODAL_PROXY_TOKEN_ID" <environment-name>`.
#
# If no container is ready, the proxy returns HTTP 503. Retry the chat
# request until the stream opens. We measure time to first text from
# the start of the successful attempt.


def start_stream(client, messages, headers):
    import openai

    deadline = monotonic() + 20 * 60
    while monotonic() < deadline:
        start = monotonic()
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                extra_headers=headers,
                reasoning_effort="none",
                temperature=0,
                max_tokens=256,
                stream=True,
            )
            return start, stream
        except openai.APIStatusError as exc:
            if exc.status_code != 503:
                raise
            sleep(2)
    raise TimeoutError("No server container became ready")


# We send the full conversation history on each turn. Using one
# [affinity key](https://modal.com/docs/guide/servers#request-routing)
# per conversation helps Modal route each turn to the same container,
# where SGLang can reuse any cached prefix.


def stream_chat():
    from openai import OpenAI

    url = ModelServer.get_url()
    key = (
        f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}"
    )
    with OpenAI(base_url=f"{url}/v1", api_key=key, max_retries=0) as client:
        print(f"Waiting for {model} at {url} ...", flush=True)
        headers = {"Modal-Routing-Affinity-Key": str(uuid.uuid4())}
        messages = []
        for prompt in [
            "In two sentences, explain why ocean tides change.",
            "Why are they stronger during a full moon?",
        ]:
            print(f"\n{prompt}")
            messages.append({"role": "user", "content": prompt})
            start, stream = start_stream(client, messages, headers)
            first = None
            reply = ""
            for chunk in stream:
                if chunk.choices and (text := chunk.choices[0].delta.content):
                    if first is None:
                        first = monotonic()
                    reply += text
                    print(text, end="", flush=True)
            if first is None:
                raise RuntimeError("No text received")
            print(f"\nFirst text in {1000 * (first - start):.0f} ms")
            messages.append({"role": "assistant", "content": reply})


# ## Try it

# The script starts a temporary Server, streams both replies, then stops the Server.
# The first run can take several minutes while SGLang downloads the weights,
# compiles kernels, and warms up.


def main():
    if not os.getenv("MODAL_PROXY_TOKEN_ID") or not os.getenv(
        "MODAL_PROXY_TOKEN_SECRET"
    ):
        raise SystemExit(
            "Export MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET first."
        )
    with app.run():
        stream_chat()


# ```bash
# uv run --script llm_inference.py
# ```

# ## Deploy

# Run `modal deploy llm_inference.py` to keep the Server available.
# Append `/v1` to the printed URL to get your OpenAI client's `base_url`.
# When you're done, run `modal app stop example-llm-serving`.
# The cache Volume persists after shutdown. If you no longer need it,
# run `modal volume delete example-sglang-weights` to free the storage.

# ## Addenda

# We include the following code for testing purposes.
# It runs the client in a Modal [Function](https://modal.com/docs/guide/functions),
# which gets the Proxy Token from a [Modal Secret](https://modal.com/docs/guide/secrets).

test_app = modal.App("example-llm-serving-test").include(app)
proxy_token_secret = modal.Secret.from_name(
    "example-proxy-token",
    required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
)


@test_app.function(
    image=modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "openai==2.54.0"
    ),
    secrets=[proxy_token_secret],
    timeout=25 * 60,
)
def remote_demo():
    stream_chat()


@test_app.local_entrypoint()
def test():
    remote_demo.remote()


if __name__ == "__main__":
    main()
