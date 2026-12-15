# # Co-fold and design new biologics with OpenDDE v2
#
# [OpenDDE v2](https://huggingface.co/aurekaresearch/OpenDDE) is an open-source,
# 1B-parameter biomolecular foundation model for all-atom structure prediction,
# constraint-conditioned co-folding, and *de novo* binder design.
#
# Here, we run OpenDDE v2 on a single GPU to predict a joint structure for a
# short peptide and an acetate ion.
#
# Run the example:
#
# ```bash
# modal run --detach opendde_predict.py
# ```
#
# Predictions are saved to the `opendde-results` [Modal Volume](https://modal.com/docs/guide/volumes)
# under `<call-id>/peptide-acetate/seed_101/predictions/peptide-acetate_sample_0.cif`.
# Open the `.cif` file in [Molstar Viewer](https://molstar.org/viewer) to see both molecules.

import json
import shlex
import subprocess
from pathlib import Path

import modal

# ## Cache the OpenDDE v2 checkpoint
#
# We use the official OpenDDE v2 image and cache the checkpoint on a
# Modal Volume on the first run.

OPENDDE_ROOT_DIR = "/opendde_data"
CHECKPOINT_REVISION = "e37b53cd1a703bb96a51daa48981126721768369"
RESULTS_DIR = Path("/results")

app = modal.App(name="example-opendde-predict")
weights_volume = modal.Volume.from_name("opendde-weights", create_if_missing=True)
results_volume = modal.Volume.from_name("opendde-results", create_if_missing=True)

image = modal.Image.from_registry(
    "aurekaresearch/opendde:v2@sha256:3d283d2cbbef944fe4c428a3ab43f980a5cad03b5cdffcd359c39bdbbfeaafcc"
).env({"OPENDDE_ROOT_DIR": OPENDDE_ROOT_DIR})


def download_checkpoint() -> str:
    from huggingface_hub import hf_hub_download

    checkpoint = hf_hub_download(
        repo_id="aurekaresearch/OpenDDE",
        filename="checkpoints/v2/opendde_v2_co.pt",
        revision=CHECKPOINT_REVISION,
        local_dir=OPENDDE_ROOT_DIR,
    )
    weights_volume.commit()
    return checkpoint


# ## Run co-folding on the GPU
#
# Each Function call writes to its own directory on the results Volume. OpenDDE
# uses each job's `modelSeeds` and writes one structure per seed.


@app.function(
    image=image,
    gpu="H100",
    volumes={OPENDDE_ROOT_DIR: weights_volume, RESULTS_DIR: results_volume},
    timeout=4 * 60 * 60,
)
def predict(jobs: list[dict]) -> None:
    call_id = modal.current_function_call_id()
    assert call_id is not None
    run_dir = RESULTS_DIR / call_id
    run_dir.mkdir(exist_ok=True)

    checkpoint = download_checkpoint()
    job_file = run_dir / "jobs.json"
    job_file.write_text(json.dumps(jobs))
    cmd = [
        "opendde",
        "pred",
        f"--input={job_file}",
        f"--out_dir={run_dir}",
        f"--load_checkpoint_path={checkpoint}",
        "--dtype=bf16",
        "--sample=1",
        "--use_msa=false",
    ]
    print(shlex.join(cmd), flush=True)
    result = subprocess.run(cmd)

    results_volume.commit()
    result.check_returncode()


SAMPLE_JOB = {
    "name": "peptide-acetate",
    "modelSeeds": [101],
    "sequences": [
        {"proteinChain": {"sequence": "ACDEFGHIK", "count": 1}},
        {"ligand": {"ligand": "CCD_ACT", "count": 1}},
    ],
}


@app.local_entrypoint()
def main(input: str | None = None):
    jobs = json.loads(Path(input).read_text()) if input is not None else [SAMPLE_JOB]
    call = predict.spawn(jobs)
    print(
        f"results Volume directory: {results_volume.name}/{call.object_id}", flush=True
    )
    call.get()


# ## Predict the backbone of an antibody loop
#
# OpenDDE can also predict the shape of the CDR-H3 loop in a single-domain antibody
# (VHH). In the [input JSON](https://github.com/modal-labs/modal-examples/blob/main/06_gpu_and_ml/protein-folding/data/opendde_7st3_vhh_h3_design.json),
# the ten `X` residues on chain B mark the loop. The rest of the antibody
# sequence is fixed. The `distance_constraint.site` field guides chain B toward
# residues 69 and 72 on the antigen (chain A) with an 8 Å distance bound.
#
# Try it out:
#
# ```bash
# modal run --detach opendde_predict.py --input data/opendde_7st3_vhh_h3_design.json
# ```
#
# Open `<call-id>/7st3_vhh_h3_design/seed_101/predictions/7st3_vhh_h3_design_sample_0.cif`
# from the `opendde-results` Volume in [Molstar Viewer](https://molstar.org/viewer).
# On chain B, residues 96–105 are labeled `UNK` and contain the predicted backbone atoms.
#
# ## References
#
# For more advanced OpenDDE examples, see the [backbone design tutorial](https://github.com/aurekaresearch/OpenDDE/blob/main/docs/design.md).
# To configure the OpenDDE runner, see the [inference guide](https://github.com/aurekaresearch/OpenDDE/blob/main/docs/inference_instructions.md).
