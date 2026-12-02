# # Co-fold proteins and ligands with OpenDDE
#
# Use [OpenDDE](https://huggingface.co/aurekaresearch/OpenDDE) on one H100
# to predict a joint structure for a short peptide and an acetate ion.
# Run the example from the directory containing this script.
#
# ```bash
# modal run opendde_predict.py
# ```
#
# Open `output/peptide-acetate/seed_101/predictions/peptide-acetate_sample_0.cif`
# in a structure viewer to see both molecules. The JSON files beside it contain
# the confidence summary and atom-level data. Pass `--input jobs.json` to use your own jobs and seeds.

import json
import shlex
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unicodedata import normalize

import modal
from modal.types import FileEntryType

# ## Install OpenDDE and cache its weights
#
# OpenDDE downloads its model weights and reference data (about 3.3 GB) on the
# first run. Keep them in a dedicated Volume so subsequent calls can reuse them.

HOURS = 60 * 60
OPENDDE_VERSION = "1.2.0"
ASSET_REVISION = "eddd563ce96571f784012edd8f045181c8f8627d"
OPENDDE_ROOT_DIR = "/opendde_data"
RESULTS_DIR = Path("/results")

app = modal.App(name="example-opendde-predict")
weights_volume = modal.Volume.from_name("opendde-weights", create_if_missing=True)
results_volume = modal.Volume.from_name("opendde-results", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04", add_python="3.12"
    )
    # RDKit's Linux wheel links against these Ubuntu 24.04 runtime libraries.
    .apt_install("libxext6=2:1.3.4-1build2", "libxrender1=1:0.9.10-1.1ubuntu0.1")
    .uv_pip_install(f"opendde[gpu]=={OPENDDE_VERSION}")
    .env(
        {
            "OPENDDE_ROOT_DIR": OPENDDE_ROOT_DIR,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .run_commands(
        'python -c "import runner.batch_inference; '
        "from opendde.config.dependency_url import DEFAULT_ASSET_REVISION as r; "
        f"assert r == '{ASSET_REVISION}', r\"",
    )
)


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
def predict(jobs: list[dict], full_data: bool = True) -> int:
    call_id = modal.current_function_call_id()
    assert call_id is not None
    run_dir = RESULTS_DIR / call_id
    run_dir.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", suffix=".json") as job_file:
        json.dump(jobs, job_file)
        job_file.flush()
        cmd = [
            "opendde",
            "pred",
            f"--input={job_file.name}",
            f"--out_dir={run_dir}",
            f"--foldcp_metrics_jsonl={run_dir / 'metrics.jsonl'}",
            f"--need_atom_confidence={str(full_data).lower()}",
            "--sample=1",
            "--use_msa=false",
            "--use_tfg_guidance=false",
        ]
        print(shlex.join(cmd), flush=True)
        status = subprocess.run(cmd).returncode

    # Publish partial successes and any ERR/ reports before the client checks status.
    results_volume.commit()
    return status


# ## Download the results
#
# The entrypoint spawns the Function, waits for it to finish, and streams each
# file from the Volume into `--out-dir` (default `./output`). Downloads include
# atom-level confidence data by default. Pass `--no-full-data` to skip those larger files.
#
# The results Volume keeps a copy after download. To remove one completed run,
# use `modal volume rm -r opendde-results CALL_ID`, replacing `CALL_ID` with
# the `fc-...` directory printed by the entrypoint.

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
    status = call.get()
    errors = []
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
        if relative.parts[0] == "ERR":
            errors.append(str(path))
    if errors:
        raise SystemExit(f"OpenDDE reported failed jobs. See {', '.join(errors)}")
    if status:
        raise SystemExit(f"OpenDDE exited with status {status}. See the Function logs.")
