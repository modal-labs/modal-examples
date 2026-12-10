# ---
# output-directory: "/tmp/ideogram-4-6"
# lambda-test: false  # requires accepting the Ideogram model license
# ---

# # Generate and edit images with Ideogram 4.6 Dev

# [Ideogram 4.6 Dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) is a
# 9.3B-parameter diffusion model that generates images from text and edits existing
# images using natural-language instructions.
#
# In this example, a Modal container loads the BF16 weights on an
# [H100 GPU](https://modal.com/docs/guide/gpu). Your local command sends a prompt,
# gets back a PNG, then sends the PNG back with instructions for how to edit it.

# ## Set up

# The weights are gated and have a [separate license](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL).
# It allows non-commercial use and commercial use by companies with less than
# US$1M in total annual revenue, including affiliates. Offering the model to
# others as an API or hosting service requires a separate agreement with Ideogram.
# Review the full terms before using the weights.

# Accept the license on the [model page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
# while signed in to Hugging Face. Then create a
# [Hugging Face token](https://huggingface.co/settings/tokens) with read access
# to the model. A Modal [Secret](https://modal.com/docs/guide/secrets) passes
# that token to the GPU container as `HF_TOKEN`.
#
# If you already have a `huggingface-secret` in the Modal Environment where
# you run this example, you can reuse it if its token can read this model.
# Otherwise, create it in that Environment:
#
# ```bash
# modal secret create --env <environment-name> huggingface-secret HF_TOKEN=hf_...
# ```

from io import BytesIO
from pathlib import Path

import modal

app = modal.App("example-ideogram-4-6")

MINUTES = 60  # seconds
MODEL_ID = "ideogram-ai/Ideogram-4.6-dev"
MODEL_REVISION = "3293483fef40536b15b2edbb9696ecb870432493"

# ## Set up the container and cache

# Ideogram 4.6 support requires building Diffusers from source. We pin a commit
# that includes `Ideogram46Pipeline` and use a [Volume](https://modal.com/docs/guide/volumes)
# to reuse the downloaded weights across GPU containers.

diffusers_commit = "7db8167bea15e9ee2db2dc23d0436ddfa6f719a8"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "accelerate==1.12.0",
        f"git+https://github.com/huggingface/diffusers.git@{diffusers_commit}",
        "opencv-python-headless==4.12.0.88",
        "torch==2.9.1",
        "torchvision==0.24.1",
        "transformers==5.18.0",
    )
    .env({"HF_HUB_CACHE": "/cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

cache = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])

with image.imports():
    import torch
    from diffusers import Ideogram46Pipeline
    from PIL import Image

# ## Run generation and editing on the GPU

# Load the pipeline once per container with `@modal.enter()`. The pipeline
# defaults to the model's recommended 12 denoising steps. To edit an image, pass
# it as a reference instead of setting output dimensions: the pipeline then
# uses the dimensions of the reference.


@app.cls(
    image=image,
    gpu="H100",
    timeout=30 * MINUTES,
    volumes={"/cache": cache},
    secrets=[hf_secret],
)
class Model:
    @modal.enter()
    def load(self):
        self.pipe = Ideogram46Pipeline.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16
        ).to("cuda")
        cache.commit()

    @modal.method()
    def inference(
        self, prompt: str, seed: int, reference: bytes | None = None
    ) -> bytes:
        generator = torch.Generator("cuda").manual_seed(seed)

        if reference is None:
            result = self.pipe(prompt, height=1024, width=1024, generator=generator)
        else:
            with Image.open(BytesIO(reference)) as source:
                result = self.pipe(
                    prompt,
                    reference_images=[[source.convert("RGB")]],
                    generator=generator,
                )

        output = BytesIO()
        result.images[0].save(output, format="PNG")
        return output.getvalue()


# ## Put it all together

# By default the example generates an image, then uses it as the reference for
# a second call that edits it. Both PNGs are saved locally.

# ```bash
# modal run ideogram_4_6.py
# ```

# To edit an existing local image instead, pass `--image-path`:

# ```bash
# modal run ideogram_4_6.py --image-path poster.png --edit-prompt "Make the background midnight blue"
# ```


@app.local_entrypoint()
def main(
    prompt: str = (
        "A screen-printed poster of a rocket taking off, with the words "
        "'NEXT STOP: ORBIT' in bold cream lettering on a rust-orange background."
    ),
    edit_prompt: str = "Make the background midnight blue. Keep the lettering and rocket unchanged.",
    image_path: str = "",
    output_dir: str = "/tmp/ideogram-4-6",
    seed: int = 0,
):
    model = Model()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if image_path:
        reference = Path(image_path).read_bytes()
    else:
        reference = model.inference.remote(prompt, seed)
        generated_path = output / "generated.png"
        generated_path.write_bytes(reference)
        print(f"Saved generated image to {generated_path}")

    edited = model.inference.remote(edit_prompt, seed, reference)
    edited_path = output / "edited.png"
    edited_path.write_bytes(edited)
    print(f"Saved edited image to {edited_path}")
