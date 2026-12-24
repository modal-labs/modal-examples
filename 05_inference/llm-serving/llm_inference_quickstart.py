# # Get started with LLM inference

# Want to run LLM inference with open-weight models on Modal?
# This is the place to start.
#
# The quickest and easiest way to get going is with
# [Model APIs](https://modal.com/docs/guide/model-apis).
# Modal runs the model on a tuned inference engine
# and takes care of the GPUs, serving, and scaling.
# You pick a model from our [Model Library](https://modal.com/library),
# create an API for it with one command, and call it from your code.
# You [pay only for the tokens you use](https://modal.com/docs/guide/model-api-pricing).
# Model APIs also have [zero data retention](https://modal.com/zdr) by default.
#
# Model APIs are OpenAI-compatible, so they are easy to swap into your existing code.
# In this example we use the [`openai` Python library](https://github.com/openai/openai-python).
# If you want to use a Model API as the model for a coding agent instead,
# see [agent integrations](https://modal.com/docs/guide/endpoint-integrations).

# ## Set up

# To use a model through a Model API, you authenticate with a
# [Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
# Create a Proxy Token and export its ID and secret as environment variables.
#
# ```bash
# modal workspace proxy-tokens create --name example-inference-token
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
# dependencies = [
#   "modal~=1.6.4",
#   "openai==2.54.0",
# ]
# ///

import json
import os
import subprocess
import sys
import time
import uuid

import modal

MINUTES = 60  # seconds

# ## Create a Model API

# Create a Model API from the [Model APIs dashboard](https://modal.com/model-apis),
# or from the CLI with `--shared` and the model's ID.
# In this example we use [GLM 5.4](https://modal.com/library/zai/glm-5-4):
#
# ```bash
# modal endpoint create --shared --name example-glm-5-4 --model zai-org/GLM-5.4
# ```
#
# See all models and their rates on the
# [pricing page](https://modal.com/docs/guide/model-api-pricing).

MODEL = "zai-org/GLM-5.4"
MODEL_API_NAME = "example-glm-5-4"

# A Model API lives in an Environment until you stop it,
# so the first run of this example creates it and later runs reuse it.
# Leaving it in place costs nothing. You pay only when you call it.


def create_model_api_if_missing():
    command = [sys.executable, "-m", "modal", "endpoint"]
    endpoints = json.loads(
        subprocess.check_output([*command, "list", "--json"], text=True)
    )
    if any(endpoint["name"] == MODEL_API_NAME for endpoint in endpoints):
        return
    subprocess.run(
        [*command, "create", "--shared", "--name", MODEL_API_NAME, "--model", MODEL],
        check=True,
    )


# ## Connect with the OpenAI client

# You can find the Model API's URL in the dashboard or with `modal endpoint info`.
# In this example we look it up in code, by the Model API's name.
#
# To call the Model API, we create an OpenAI client with two settings.
# The base URL is the Model API's URL followed by `/v1`.
# The API key is the Proxy Token ID and secret, joined with a period.
#
# A new Model API takes a moment to start answering, so we wait until it lists its model.


def connect():
    import openai

    server = modal.Server.from_name(f"ep-{MODEL_API_NAME}", "Server")
    api_key = (
        f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}"
    )
    deadline = time.monotonic() + 5 * MINUTES
    while time.monotonic() < deadline:
        try:
            if url := server.get_url():
                client = openai.OpenAI(base_url=f"{url}/v1", api_key=api_key)
                client.models.list()
                return client
        except openai.AuthenticationError:  # waiting will not fix a rejected token
            raise
        except (modal.exception.NotFoundError, openai.APIError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Model API {MODEL_API_NAME!r} is not ready.")


# ## Text in, text out

# The [Chat Completions API](https://platform.openai.com/docs/api-reference/chat)
# takes a list of messages and returns the model's reply.
# The `usage` field counts the tokens you are billed for.


def chat(client, model: str):
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You answer in one short sentence."},
            {"role": "user", "content": "Why do people use open-weight models?"},
        ],
    )
    message = completion.choices[0].message
    print("Reasoning:", message.reasoning_content)
    print("Answer:", message.content)
    usage = completion.usage
    print(f"Tokens: {usage.prompt_tokens} in, {usage.completion_tokens} out")


# GLM 5.4 reasons before it answers.
# With open-weight models you get the model's full reasoning, not a summary.
# It comes back in `reasoning_content`, separate from the answer in `content`,
# and counts as output tokens.
#
# ```
# Reasoning: The user asks why people use open-weight models. I need to answer in one
# short sentence.
# Answer: People use open-weight models because they can be freely downloaded,
# modified, self-hosted, and fine-tuned for privacy, cost savings, and customization
# without relying on a proprietary API.
# Tokens: 28 in, 58 out
# ```

# ## Stream the reply

# Pass `stream=True` to get tokens as they are generated.
# The reasoning streams first, in `reasoning_content`, followed by the answer in `content`.


def stream(client, model: str):
    chunks = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Write a haiku about GPUs."}],
        stream=True,
    )
    for chunk in chunks:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if text := getattr(delta, "reasoning_content", None) or delta.content:
            print(text, end="", flush=True)
    print()


# We cut most of the reasoning from the output below to keep it short.
#
# ```
# The user wants a haiku about GPUs (Graphics Processing Units). A haiku is a
# traditional Japanese poem with a 5-7-5 syllable structure.
#
# Let me think about GPUs: they're parallel processors, they render graphics, they
# power AI/machine learning, they have thousands of cores, ...
#
# Check: "Thousands of cores hum" = Thou(1)-sands(2) of(3) cores(4) hum(5) = 5 ✓
# ...
#
# Thousands of cores hum—
# rendering worlds in silence,
# silicon that dreams.
# ```

# ## Use the Responses API

# Model APIs also support the
# [Responses API](https://platform.openai.com/docs/api-reference/responses).
# A response is a list of output items, here a `reasoning` item and a `message` item,
# and `output_text` joins the text of the messages.


def respond(client, model: str):
    response = client.responses.create(
        model=model,
        instructions="You answer in one short sentence.",
        input="What is the difference between a GPU and a CPU?",
    )
    print("Output items:", [item.type for item in response.output])
    print("Answer:", response.output_text)


# ```
# Output items: ['reasoning', 'message']
# Answer: A CPU has a few powerful cores optimized for sequential general-purpose
# tasks, while a GPU has thousands of smaller cores designed to process many simple
# operations in parallel, making it ideal for graphics and AI workloads.
# ```

# ## Image in

# Models that accept images take them as an `image_url` part of a message.
# The URL can be a link, as here, or a base64
# [data URL](https://developer.mozilla.org/en-US/docs/Web/URI/Reference/Schemes/data)
# for a local file.
# [This page](https://modal.com/docs/guide/model-api-pricing)
# lists the input types each model accepts.

IMAGE_URL = "https://modal-cdn.com/golden-gate-bridge.jpg"


def describe_image(client, model: str):
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in one sentence."},
                    {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                ],
            }
        ],
    )
    print(completion.choices[0].message.content)


# ![The Golden Gate Bridge](https://modal-cdn.com/golden-gate-bridge.jpg)
#
# ```
# The iconic Golden Gate Bridge with its distinctive orange-red towers and suspension
# cables stretches across calm blue waters in San Francisco, framed by green hills and
# a partly cloudy sky, with a brick building visible in the foreground.
# ```

# ## Video in

# Video works the same way, with a `video_url` part.
# We send a short clip and ask what happens in it.

VIDEO_URL = "https://modal-cdn.com/cliff_jumping.mp4"


def describe_video(client, model: str):
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What happens in this video?"},
                    {"type": "video_url", "video_url": {"url": VIDEO_URL}},
                ],
            }
        ],
    )
    print(completion.choices[0].message.content)


# <video controls muted>
# <source src="https://modal-cdn.com/cliff_jumping.mp4" type="video/mp4">
# </video>
#
# ```
# The video begins with a first-person perspective as the camera operator points
# toward a shirtless young man standing near a stone building (00:00-00:03). The young
# man then turns and begins to run. He sprints past a group of onlookers who are
# filming him with their phones and cameras (00:05). Reaching the edge of a high cliff
# overlooking the ocean, he leaps off, diving into the water far below (00:06-00:07).
# Shortly after, the person holding the camera runs to the edge and jumps off the
# cliff as well, capturing the fall toward the water from a first-person view (00:08).
# ```

# ## Get structured output

# When your code consumes the reply, ask for JSON that matches a schema.
# Pass a [Pydantic](https://docs.pydantic.dev) model as the `text_format`
# and the client returns the reply parsed into an instance of it.
# We use the Responses API here.
# Text, images, streaming, tool calls, and structured output
# all work with either API, so use the one you prefer.


def extract(client, model: str):
    from pydantic import BaseModel

    class Model(BaseModel):
        name: str
        developer: str
        parameters_in_billions: float
        open_weights: bool

    response = client.responses.parse(
        model=model,
        instructions="Extract the model details.",
        input="GLM 5.4 is an open-weight model from Z.ai, with about 750 billion parameters.",
        text_format=Model,
    )
    print(repr(response.output_parsed))


# ```
# Model(name='GLM 5.4', developer='Z.ai', parameters_in_billions=750.0, open_weights=True)
# ```

# ## Build an agent that calls tools

# An agent is a model calling tools in a loop.
# We describe each tool to the model with a JSON schema.
# When the model wants to use one, it replies with `tool_calls` instead of an answer.
# We run the matching Python function, add the result to the conversation,
# and ask again, until the model answers.
#
# Our agent gets two tools. The weather comes from a small table
# so that the example gives the same answer every time.

WEATHER = {"Halifax": -3, "San Francisco": 14, "Singapore": 31}  # degrees Celsius


def get_weather(city: str) -> str:
    if city not in WEATHER:
        return f"No weather data for {city}."
    return f"{WEATHER[city]} degrees Celsius"


def celsius_to_fahrenheit(celsius: float) -> str:
    return f"{celsius * 9 / 5 + 32:.1f} degrees Fahrenheit"


TOOLS = {"get_weather": get_weather, "celsius_to_fahrenheit": celsius_to_fahrenheit}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current temperature in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "celsius_to_fahrenheit",
            "description": "Convert a temperature from Celsius to Fahrenheit.",
            "parameters": {
                "type": "object",
                "properties": {"celsius": {"type": "number"}},
                "required": ["celsius"],
            },
        },
    },
]

# Every request in the loop repeats the conversation so far.
# The `Modal-Routing-Affinity-Key` header tells Modal to
# [route those requests to the same place](https://modal.com/docs/guide/endpoints#affinity-routing),
# where the earlier turns are already cached. Cached input tokens are cheaper and faster.
# Use one key per conversation.


def run_agent(client, model: str, question: str, max_turns: int = 10) -> str:
    messages = [{"role": "user", "content": question}]
    headers = {"Modal-Routing-Affinity-Key": str(uuid.uuid4())}
    for _ in range(max_turns):
        completion = client.chat.completions.create(
            model=model, messages=messages, tools=TOOL_SCHEMAS, extra_headers=headers
        )
        message = completion.choices[0].message
        messages.append(message)  # send the reply back unchanged, reasoning included
        if not message.tool_calls:
            return message.content
        for tool_call in message.tool_calls:
            name, arguments = tool_call.function.name, tool_call.function.arguments
            try:
                result = TOOLS[name](**json.loads(arguments))
            except Exception as error:  # tell the model, so it can try again
                result = f"error: {error!r}"
            print(f"  {name}({arguments}) -> {result}")
            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": result}
            )
    return "Ran out of turns."


# ## Put it all together

# We run every section with GLM 5.4, and finish with the agent.

QUESTION = "Which is warmer right now, Halifax or Singapore? Give both temperatures in Fahrenheit."


def demo():
    client = connect()
    sections = {
        "Text in, text out": chat,
        "Stream the reply": stream,
        "Use the Responses API": respond,
        "Image in": describe_image,
        "Video in": describe_video,
        "Get structured output": extract,
    }
    for title, section in sections.items():
        print(f"\n## {title}")
        section(client, MODEL)

    print("\n## Agent")
    print("Answer:", run_agent(client, MODEL, QUESTION))


def main():
    create_model_api_if_missing()
    demo()


# Run the example:
#
# ```bash
# uv run --script llm_inference_quickstart.py
# ```
#
# The agent looks up both temperatures, converts them, and answers:
#
# ```
# ## Agent
#   get_weather({"city": "Halifax"}) -> -3 degrees Celsius
#   get_weather({"city": "Singapore"}) -> 31 degrees Celsius
#   celsius_to_fahrenheit({"celsius": -3}) -> 26.6 degrees Fahrenheit
#   celsius_to_fahrenheit({"celsius": 31}) -> 87.8 degrees Fahrenheit
# Answer: Singapore is much warmer right now.
#
# - **Halifax:** 26.6°F (-3°C)
# - **Singapore:** 87.8°F (31°C)
#
# That's a difference of about 61°F.
# ```

# ## Next steps

# - **Connect a coding agent.** OpenCode, Codex, Claude Code, Hermes Agent, and others
#   can use a Model API as their model.
#   See [agent integrations](https://modal.com/docs/guide/endpoint-integrations).
# - **Use the Anthropic SDK.** Model APIs also support the Anthropic-compatible
#   Messages API at `/v1/messages`.
# - **Keep inference in Europe.** [EU models](https://modal.com/docs/guide/model-apis#eu-models)
#   keep inference traffic within the European Economic Area.
# - **Move to dedicated capacity.** An [Endpoint](https://modal.com/docs/guide/endpoints)
#   serves a model, or your own fine-tuned weights, on GPUs reserved for you,
#   billed for compute instead of tokens.
#   You can reuse the client code in this example with the Endpoint's
#   base URL and model name.
#   An Endpoint is a Modal App, so you can
#   [view its generated source](https://modal.com/docs/guide/endpoints#view-the-generated-source)
#   and copy it into your own App to customize the serving code.
#   See [this example](https://modal.com/docs/examples/llm_endpoint)
#   for more on creating and testing an Endpoint.

# ## Clean up

# A Model API is billed per token, so it costs nothing while idle.
# Stop it when you no longer need it:
#
# ```bash
# modal endpoint stop example-glm-5-4
# ```

# ## Addenda

# We include the following code for testing purposes.
# It runs the example in a Modal [Function](https://modal.com/docs/guide/functions),
# which gets the Proxy Token from a [Modal Secret](https://modal.com/docs/guide/secrets).

app = modal.App("example-model-apis")

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("openai==2.54.0")

proxy_token_secret = modal.Secret.from_name(
    "example-proxy-token",
    required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
)


@app.function(image=image, secrets=[proxy_token_secret], timeout=20 * MINUTES)
def remote_demo():
    demo()


@app.local_entrypoint()
def test():
    create_model_api_if_missing()
    remote_demo.remote()


if __name__ == "__main__":
    main()
