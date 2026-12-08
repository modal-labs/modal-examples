# # Co-folding and Design new biologics with OpenDDE v2
#
# Use [OpenDDE v2](https://huggingface.co/aurekaresearch/OpenDDE) on one H100
# to predict a joint structure for a short peptide and an acetate ion.
# Run the example from the directory containing this script.
#
# ```bash
# modal run --detach opendde_predict.py
# ```
#
# Open `output/peptide-acetate/seed_101/predictions/peptide-acetate_sample_0.cif`
# in a structure viewer to see both molecules. The JSON files beside it contain
# the confidence summary and atom-level data. Pass `--input jobs.json` to use your own jobs and seeds.

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unicodedata import normalize

import modal
from modal.types import FileEntryType

# ## Cache the OpenDDE v2 checkpoint
#
# The official OpenDDE 2.0.0 image includes the GPU runtime. The first call
# downloads the general-purpose v2 checkpoint (2.04 GB) and checks its SHA-256
# against the release manifest before publishing it to the weights Volume.
# OpenDDE caches its reference data on the same Volume. The
# [v2 weights license](https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/LICENSE-OpenDDE-v2.md)
# requires prior written authorization for external model services.

HOURS = 60 * 60
OPENDDE_ROOT_DIR = "/opendde_data"
RESULTS_DIR = Path("/results")

app = modal.App(name="example-opendde-predict")
weights_volume = modal.Volume.from_name("opendde-weights", create_if_missing=True)
results_volume = modal.Volume.from_name("opendde-results", create_if_missing=True)

image = modal.Image.from_registry(
    "aurekaresearch/opendde:v2@sha256:3d283d2cbbef944fe4c428a3ab43f980a5cad03b5cdffcd359c39bdbbfeaafcc"
).env({"OPENDDE_ROOT_DIR": OPENDDE_ROOT_DIR})


def cache_v2_checkpoint():
    from opendde.config.model_manifest import checkpoint_url, verify_checkpoint_file
    from opendde.utils.download import download_from_url

    checkpoint = Path(OPENDDE_ROOT_DIR) / "checkpoint" / "opendde_v2.pt"
    if checkpoint.is_file():
        return

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as staging_dir:
        staged = Path(staging_dir) / checkpoint.name
        download_from_url(checkpoint_url(checkpoint.name), str(staged))
        verify_checkpoint_file(staged)
        staged.replace(checkpoint)
    weights_volume.commit()


# ## Run co-folding on the GPU
#
# Each Function call writes to its own directory on the results Volume. OpenDDE
# uses each job's `modelSeeds` and writes one structure per seed. MSA lookup is
# disabled, so the input sequence stays off the public ColabFold MSA server.


@app.function(
    image=image,
    gpu="H100",
    volumes={OPENDDE_ROOT_DIR: weights_volume, RESULTS_DIR: results_volume},
    timeout=4 * HOURS,
)
def predict(jobs: list[dict], full_data: bool = True) -> None:
    call_id = modal.current_function_call_id()
    assert call_id is not None
    run_dir = RESULTS_DIR / call_id
    run_dir.mkdir(exist_ok=True)

    cache_v2_checkpoint()
    # OpenDDE also writes a preprocessed copy of the input under its output directory.
    # Keep that workspace on the container and publish just predictions and errors.
    with TemporaryDirectory() as scratch:
        job_file = Path(scratch) / "jobs.json"
        job_file.write_text(json.dumps(jobs))
        output = Path(scratch) / "out"
        cmd = [
            "opendde",
            "pred",
            f"--input={job_file}",
            f"--out_dir={output}",
            "--model_name=opendde_v2",
            "--dtype=bf16",
            f"--need_atom_confidence={str(full_data).lower()}",
            "--sample=1",
            "--use_msa=false",
            "--use_tfg_guidance=false",
        ]
        print(shlex.join(cmd), flush=True)
        result = subprocess.run(cmd)
        for folder in output.glob("*/seed_*/predictions"):
            shutil.copytree(
                folder, run_dir / folder.relative_to(output), dirs_exist_ok=True
            )
        if (output / "ERR").is_dir():
            shutil.copytree(output / "ERR", run_dir / "ERR", dirs_exist_ok=True)

    results_volume.commit()
    result.check_returncode()


# ## Download the results
#
# The entrypoint spawns the Function, waits for it, and copies the run's files
# from the Volume into `--out-dir` (default `./output`). Pass `--no-full-data`
# to skip the larger atom-level confidence files.
#
# Each run has its own `fc-...` directory on the `opendde-results` Volume. The
# entrypoint prints it before waiting, and `modal volume ls opendde-results`
# lists them all. With `--detach`, the run completes even if the local client
# exits, and a failed OpenDDE process still leaves its predictions and `ERR/`
# reports there. Fetch or delete a run with:
#
# ```bash
# modal volume get opendde-results fc-XXXX .
# modal volume rm -r opendde-results fc-XXXX
# ```

SAMPLE_JOB = {
    "name": "peptide-acetate",
    "modelSeeds": [101],
    "sequences": [
        {"proteinChain": {"sequence": "ACDEFGHIK", "count": 1}},
        {"ligand": {"ligand": "CCD_ACT", "count": 1}},
    ],
}


@app.local_entrypoint()
def main(input: str | None = None, out_dir: str = "./output", full_data: bool = True):
    jobs = json.loads(Path(input).read_text()) if input is not None else [SAMPLE_JOB]

    # Check before starting the GPU so every job has a distinct local directory,
    # including on filesystems that ignore case or normalize Unicode.
    names = {}
    for job in jobs:
        name = job["name"]
        key = normalize("NFC", name.casefold())
        if key in names:
            raise ValueError(
                f"Choose distinct job names for {names[key]!r} and {name!r}."
            )
        names[key] = name

    call = predict.spawn(jobs, full_data)
    print(
        f"Results Volume directory: {results_volume.name}/{call.object_id}", flush=True
    )
    call.get()
    for entry in results_volume.iterdir(call.object_id, recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        relative = Path(entry.path).relative_to(call.object_id)
        path = Path(out_dir) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        # Stage a private file and publish it only after the download completes.
        with TemporaryDirectory(dir=path.parent) as staging_dir:
            with NamedTemporaryFile(dir=staging_dir, delete=False) as dest:
                dest.writelines(results_volume.read_file(entry.path))
            Path(dest.name).replace(path)
        print(path)


# ## Predict the backbone of an antibody loop
#
# OpenDDE can predict the shape of the CDR-H3 loop in a single-domain antibody
# (VHH). In the [input JSON](https://github.com/modal-labs/modal-examples/blob/main/06_gpu_and_ml/protein-folding/data/opendde_7st3_vhh_h3_design.json),
# the ten `X` residues on chain B mark the loop. The rest of the antibody
# sequence is fixed. The `distance_constraint.site` field guides chain B toward
# residues 69 and 72 on the antigen (chain A) with an 8 Å distance bound.
#
# From the directory containing this script, pass the JSON file to the Modal
# entrypoint. It sends the job to the GPU Function, which runs
# `opendde pred --input` and produces one backbone sample without an MSA.
#
# ```bash
# modal run --detach opendde_predict.py --input data/opendde_7st3_vhh_h3_design.json
# ```
#
# Open `output/7st3_vhh_h3_design/seed_101/predictions/7st3_vhh_h3_design_sample_0.cif`
# in a structure viewer. On chain B, residues 96–105 are labeled `UNK` and
# contain the predicted backbone atoms.
#
# ## References
#
# For more advanced OpenDDE examples, see the [backbone design tutorial](https://github.com/aurekaresearch/OpenDDE/blob/main/docs/design.md).
# To configure the OpenDDE runner, see the [inference guide](https://github.com/aurekaresearch/OpenDDE/blob/main/docs/inference_instructions.md).
