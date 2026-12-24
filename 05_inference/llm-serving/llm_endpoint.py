# # Run LLM inference with Endpoints

# Unlike [Model APIs](https://modal.com/docs/guide/model-apis), which charge per token, a Modal
# [Endpoint](https://modal.com/docs/guide/endpoints) bills you for dedicated
# GPU capacity and other resources [while its containers run](https://modal.com/docs/guide/endpoints#pricing).
# Each container runs a copy of the inference server on one or more GPUs.
# You pay by the second, even between requests.
# Modal sets up the inference server for your open-weight model and gives
# you an OpenAI-compatible URL.
# You have control over how the Endpoint scales. If it scales to zero
# containers, compute charges stop. The next request triggers a _cold start_
# and waits for a new container to load the model onto the GPU.
#
# Under the hood, each Endpoint is backed by a [Modal App](https://modal.com/docs/guide/apps).
# In the dashboard, you can
# [inspect the Python source code](https://modal.com/docs/guide/endpoints#view-the-generated-source)
# Modal generates to serve your model. If you want full control over the
# inference server, you can copy that code, customize it, and deploy it
# as a separate Modal App.
#
# If you're new to LLM inference, we recommend starting with a Model API
# and benchmarking it on your workload. If you regularly hit the model's
# [concurrency limit](https://modal.com/docs/guide/model-apis#model-limits)
# or need more predictable response times at peak load, try the same workload
# on an Endpoint. You get dedicated GPU capacity and can control how it
# scales as traffic grows. An Endpoint also lets you
# [serve custom weights](https://modal.com/docs/guide/endpoints#serve-custom-weights)
# from Hugging Face or a Modal Volume.
#
# In this example, we'll deploy [Qwen4-35B-A3B](https://modal.com/library/qwen/qwen4-35b-a3b)
# on an Endpoint and measure how many requests one container can handle
# at once before requests start to queue.

# ## Set up

# To use a model through an Endpoint, you authenticate with a
# [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
# Create a Proxy Token and export its ID and secret as environment variables.
#
# ```bash
# modal workspace proxy-tokens create --name example-llm-endpoint-token
# export MODAL_PROXY_TOKEN_ID=wk-... MODAL_PROXY_TOKEN_SECRET=ws-...
# ```
#
# If your Workspace uses [RBAC](https://modal.com/docs/guide/rbac#proxy-tokens),
# grant the token access to your Environment with
# `modal workspace proxy-tokens allow "$MODAL_PROXY_TOKEN_ID" <environment-name>`.
#
# This example is a script that runs on your machine.
# [`uv`](https://docs.astral.sh/uv/) installs its dependencies from the metadata below.
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["modal==1.7.0", "openai==2.54.0"]
# ///

import asyncio
import json
import os
import subprocess
import sys
from itertools import cycle
from math import ceil
from time import perf_counter, sleep

import modal

MINUTES = 60  # seconds

# ## Deploy your Endpoint

# The script creates the Endpoint if it doesn't already exist in your
# current Environment.
# We set `--max-containers 1` so all requests go to the same container.

MODEL = "Qwen/Qwen4-35B-A3B"
ENDPOINT_NAME = "example-qwen4-35b-a3b-endpoint"
ENDPOINT_CLI = [sys.executable, "-m", "modal", "endpoint"]


def create_endpoint_if_missing():
    endpoints = json.loads(subprocess.check_output([*ENDPOINT_CLI, "list", "--json"]))
    if any(endpoint["name"] == ENDPOINT_NAME for endpoint in endpoints):
        return
    subprocess.run(
        [
            *ENDPOINT_CLI,
            "create",
            f"--name={ENDPOINT_NAME}",
            f"--model={MODEL}",
            "--min-containers=0",
            "--max-containers=1",
            "--scaledown-window=60",
        ],
        check=True,
    )


# When you run the example, open the Endpoint in the
# [dashboard](https://modal.com/endpoints) and select **Source**.
# The first line of `serve.py` shows which GPUs and inference engine the
# Endpoint uses. Scroll down to [`@app.server()`](https://modal.com/docs/guide/servers)
# to see the scaling settings from our CLI command.
#
# With a minimum of zero containers and a 60-second scaledown window,
# the Endpoint can scale to zero after a minute without requests.
# Modal caches the weights, but a cold start can still take several minutes.
# We'll start the clock once the server is ready.

# ## Wait for the Endpoint

# We use `modal endpoint info` to wait for the deployment to go live
# and get the URL and model name for the
# [OpenAI client](https://modal.com/docs/examples/llm_inference_quickstart#connect-with-the-openai-client).
# If the name is already in use, we check the model before sending any traffic.


def wait_for_endpoint():
    print(f"Waiting for {ENDPOINT_NAME} to go live...")
    deadline = perf_counter() + 20 * MINUTES
    while perf_counter() < deadline:
        info = json.loads(
            subprocess.check_output([*ENDPOINT_CLI, "info", ENDPOINT_NAME, "--json"])
        )
        if info["serving_mode"] != "dedicated" or info["repo_id"] not in (
            MODEL,
            f"{MODEL}-FP8",
        ):
            raise RuntimeError(
                f"{ENDPOINT_NAME} is not an Endpoint serving {MODEL}. "
                "Choose another ENDPOINT_NAME."
            )
        if info["status"] == "live" and info["service_url"]:
            return info["service_url"], info["model_name"]
        if info["status"] not in ("provisioning", "live"):
            raise RuntimeError(f"Endpoint {ENDPOINT_NAME} is {info['status']}.")
        sleep(10)
    raise TimeoutError(f"Endpoint {ENDPOINT_NAME} did not go live.")


# ## Set up the benchmark

# We ask the model to explain science topics to different audiences, from
# tides for sailors to lightning for hikers. We turn off reasoning
# (`reasoning_effort="none"`), set the temperature to zero, and limit the
# length of each reply.
#
# We test seven levels of concurrency, from 8 to 256 requests in flight.
# To keep eight requests in flight, we start eight workers. Each sends a
# new prompt as soon as it gets a reply.
#
# After 30 seconds, we stop sending requests and wait for the remaining
# replies. We calculate throughput by dividing the total number of output
# tokens by the elapsed time, including the wait for the last reply.

PROMPTS = [
    f"Write a 300-word explanation of {topic} for {reader}."
    for topic in ["tides", "auroras", "fog", "lightning", "snow", "rainbows"]
    for reader in ["hikers", "pilots", "sailors", "gardeners"]
]


async def benchmark(client, model, concurrency):
    prompts = cycle(PROMPTS)
    latencies = []
    start = perf_counter()

    async def worker():
        tokens = 0
        while perf_counter() - start < 30:
            sent = perf_counter()
            reply = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": next(prompts)}],
                temperature=0,
                reasoning_effort="none",
                max_tokens=512,
            )
            latencies.append(perf_counter() - sent)
            tokens += reply.usage.completion_tokens
        return tokens

    counts = await asyncio.gather(*(worker() for _ in range(concurrency)))
    throughput = sum(counts) / (perf_counter() - start)
    p95 = sorted(latencies)[ceil(0.95 * len(latencies)) - 1]
    print(f"{concurrency:3} in flight   {throughput:,.0f} tokens/s   p95 {p95:.2f}s")


# ## Run the benchmark

# We append `/v1` to the Endpoint URL and use the Proxy Token ID and
# secret, joined by a period, as the OpenAI client's API key.
#
# A live Endpoint can have zero running containers. During a cold start,
# the client retries `/v1/models` with backoff. Once the server is ready,
# we time each concurrency level once with retries turned off.


async def demo(url, model):
    import openai

    token_id = os.environ["MODAL_PROXY_TOKEN_ID"]
    secret = os.environ["MODAL_PROXY_TOKEN_SECRET"]
    async with openai.AsyncOpenAI(
        base_url=f"{url}/v1",
        api_key=f"{token_id}.{secret}",
        max_retries=0,
    ) as client:
        print("Waiting for the Endpoint to be ready...")
        async with asyncio.timeout(20 * MINUTES):
            await client.with_options(max_retries=180).models.list()

        for concurrency in [8, 48, 96, 128, 157, 192, 256]:
            await benchmark(client, model, concurrency)


def main():
    if not os.getenv("MODAL_PROXY_TOKEN_ID") or not os.getenv(
        "MODAL_PROXY_TOKEN_SECRET"
    ):
        raise SystemExit(
            "Export MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET first."
        )
    create_endpoint_if_missing()
    url, model = wait_for_endpoint()
    asyncio.run(demo(url, model))


# Run the example.
#
# ```bash
# uv run --script llm_endpoint.py
# ```
#
# The script prints throughput and p95 latency at each concurrency level.

# ## How much traffic can one container handle?

# For the run shown below, Modal's default configuration uses SGLang to
# serve Qwen4-35B-A3B with FP8 weights on a single NVIDIA B200 GPU.
# To check your Endpoint's configuration, open `serve.py` under **Source**
# in the [dashboard](https://modal.com/endpoints).
#
# The top chart shows throughput in output tokens per second.
# The bottom chart shows p95 end-to-end (E2E) latency.
#
# ![As concurrent requests increase, throughput rises and then flattens near the dashed line. Beyond that point, p95 latency rises more steeply.](https://modal-cdn.com/marketing/images/qwen4-throughput-30s.webp)
#
# At first, the container generates more tokens per second as we send
# more requests in parallel. Past the dashed line, throughput levels off
# while p95 latency keeps rising. The container is saturated for this
# workload, so additional requests wait in the queue.

# ## Scale to more containers

# We set `--max-containers 1` to measure how much traffic one container
# can handle. If you need more throughput, raise **Max containers** under
# **Overview → Autoscaling** in the Endpoint dashboard. Modal can then
# add containers as traffic grows. You pay for each additional container
# while it runs.

# ## Clean up

# When you're done, stop the Endpoint to delete the deployment and its model cache.
#
# ```bash
# modal endpoint stop example-qwen4-35b-a3b-endpoint
# ```

# ## Addenda

# We include the following code for testing purposes.
# It runs the example in a Modal [Function](https://modal.com/docs/guide/functions),
# which gets the Proxy Token from a [Modal Secret](https://modal.com/docs/guide/secrets).

app = modal.App("example-llm-endpoint")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("openai==2.54.0")
proxy_token_secret = modal.Secret.from_name(
    "example-proxy-token",
    required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
)


@app.function(image=image, secrets=[proxy_token_secret], timeout=20 * MINUTES)
async def remote_demo(url, model):
    await demo(url, model)


@app.local_entrypoint()
def test():
    create_endpoint_if_missing()
    url, model = wait_for_endpoint()
    remote_demo.remote(url, model)


if __name__ == "__main__":
    main()
