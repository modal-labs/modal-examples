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

import json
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
    from diffusers.utils import load_image
    from PIL import Image

# ## Run generation and editing on the GPU

# Load the pipeline once per container with `@modal.enter()`. We keep the
# [recommended sampler settings](https://huggingface.co/docs/diffusers/main/en/api/pipelines/ideogram4_6):
# 12 denoising steps, the resolution-aware logit-normal schedule, and no
# classifier-free guidance. To edit an image, pass it as a reference and omit
# the output dimensions. The pipeline matches the reference size and uses
# OpenCV to restore pixels it identifies as unchanged.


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
                    reference_images=[[load_image(source)]],
                    generator=generator,
                )

        output = BytesIO()
        result.images[0].save(output, format="PNG")
        return output.getvalue()


# ## Write the captions

# Ideogram accepts plain text, but its [prompting guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md)
# recommends structured JSON. The generation caption describes the whole image,
# with a literal text field and bounding boxes in normalized coordinates
# `[y_min, x_min, y_max, x_max]`. The edit uses an instruction caption: it
# names the reference, specifies one change, and says what to keep. We write
# both captions directly so we don't need a separate prompt upsampler.

POSTER_CAPTION = {
    "high_level_description": "A full-bleed retro space travel graphic with a single title above a centered rocket.",
    "style_description": {
        "aesthetics": "bold, minimal, high contrast",
        "lighting": "flat and even",
        "medium": "graphic_design",
        "art_style": "flat vector artwork, simple geometric shapes",
        "color_palette": ["#B84324", "#FFF0CD", "#1B2838"],
    },
    "compositional_deconstruction": {
        "background": "A solid burnt-orange field fills the square canvas edge to edge.",
        "elements": [
            {
                "type": "text",
                "bbox": [110, 120, 240, 880],
                "text": "LIFTOFF",
                "desc": "One centered line of bold ivory uppercase sans-serif lettering.",
            },
            {
                "type": "obj",
                "bbox": [315, 310, 830, 690],
                "desc": "A simple ivory rocket with a round navy porthole and a small stylized ivory exhaust plume. The rocket is centered below the title and points straight up.",
            },
        ],
    },
}

RECOLOR_CAPTION = {
    "instruction_caption": {
        "high_level_instruction": "Recolor the rocket body and fins from image 1, leaving the rest of the graphic unchanged.",
        "content_change_instructions": [],
        "content_that_stay_the_same": [
            {
                "type": "text_reference:text_same",
                "desc": 'Keep the ivory "LIFTOFF" title from image 1 exactly as it is.',
            },
            {
                "type": "background_reference",
                "desc": "Keep the edge-to-edge burnt-orange background from image 1.",
            },
        ],
        "style_change_instructions": [
            {
                "type": "color_palette",
                "desc": "Change only the body and fins of the rocket from image 1 from ivory to bright turquoise. Keep the navy porthole and ivory exhaust plume unchanged.",
            },
        ],
        "style_that_stay_the_same": [
            {
                "type": "style_reference",
                "desc": "Keep the flat vector style and layout of image 1.",
            },
        ],
    },
}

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
    prompt: str = json.dumps(POSTER_CAPTION, separators=(",", ":"), ensure_ascii=False),
    edit_prompt: str = json.dumps(
        RECOLOR_CAPTION, separators=(",", ":"), ensure_ascii=False
    ),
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
