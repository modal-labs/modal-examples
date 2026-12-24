# # GPUs: Run code on a GPU

# Add `gpu=` to a Modal primitive, such as a Function, Server, or Sandbox,
# to run it on a [GPU](https://modal.com/docs/guide/gpu).
# To use GPUs, your Workspace needs a [payment method](https://modal.com/settings/billing).

# This example runs `nvidia-smi`, which prints details about the GPU.
# The NVIDIA driver is already installed, so you don't need to set it up.

import subprocess

import modal

app = modal.App("example-basic-gpus")


@app.function(gpu="L40S")
def check_gpu():
    subprocess.run(["nvidia-smi"], check=True)


@app.local_entrypoint()
def main():
    check_gpu.remote()


# Run this with:

# ```bash
# modal run basic_gpus.py
# ```

# To run a model on the GPU, see how to [store its weights in a Volume](https://modal.com/docs/guide/model-weights)
# and [load them once per container](https://modal.com/docs/guide/lifecycle-functions).
