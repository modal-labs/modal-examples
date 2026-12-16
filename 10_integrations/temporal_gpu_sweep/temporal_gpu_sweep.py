# ---
# cmd: ["modal", "run", "10_integrations/temporal_gpu_sweep/temporal_gpu_sweep.py"]
# lambda-test: false  # missing-secret
# ---

# # Burst Temporal workers onto GPUs with Modal

# [Temporal Serverless Workers on Modal](https://docs.temporal.io/serverless-workers/modal)
# let Temporal Cloud invoke a Modal Function when workflow and activity tasks need capacity.
# The Function starts a Temporal worker, which drains tasks and exits.
# This example uses those workers to run a small PyTorch hyperparameter sweep:
# Temporal durably fans out the trials, and Modal supplies GPUs only while work is waiting.

# ## Setup

# The integration is in pre-release. Once Temporal Cloud enables it for your account,
# connect your Modal workspace under **Settings → Connections → Modal** in Temporal Cloud.
# Then create a Modal Secret with your Temporal credentials:

# ```bash
# modal secret create temporal-cloud-credentials \
#   TEMPORAL_ADDRESS=<namespace-grpc-endpoint> \
#   TEMPORAL_NAMESPACE=<namespace> \
#   TEMPORAL_API_KEY=<api-key>
# ```

# Create the Secret in the Modal environment where you run this example, then deploy the worker:

# ```bash
# modal deploy 10_integrations/temporal_gpu_sweep/temporal_gpu_sweep.py
# ```

# In Temporal Cloud, open your namespace and create a Worker Deployment named
# `example-temporal-gpu-sweep` with Build ID `build-1`. Select Modal compute and enter
# App `example-temporal-gpu-sweep`, Function `temporal_worker`, and the Modal environment
# used above. Select the connected Modal workspace. The creation form validates the
# compute configuration and sets the initial version as current. See Temporal's
# [deployment guide](https://docs.temporal.io/production-deployment/worker-deployments/serverless-workers/modal)
# for the equivalent CLI commands.

import os
import time
import uuid
from datetime import timedelta

import modal

APP_NAME = "example-temporal-gpu-sweep"
DEPLOYMENT_NAME = "example-temporal-gpu-sweep"
BUILD_ID = "build-1"  # Bump when workflow or activity code changes.
TASK_QUEUE = "example-temporal-gpu-sweep"
FUNCTION_TIMEOUT = timedelta(minutes=4)

temporal_secret = modal.Secret.from_name(
    "temporal-cloud-credentials",
    required_keys=["TEMPORAL_ADDRESS", "TEMPORAL_NAMESPACE", "TEMPORAL_API_KEY"],
)

# Temporal's workflow sandbox imports workflow definitions separately from this file,
# so the workflow and activity live in the small `sweep_worker` package included in the Image.

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "numpy==2.2.6",
        "temporalio-modal-function-worker==0.0.1",
        "torch==2.7.1",
    )
    .add_local_python_source("sweep_worker")
)
app = modal.App(APP_NAME, image=image)


def configure(config) -> None:
    from sweep_worker.definitions import SweepWorkflow, train_trial

    config.client_connect_config["tls"] = True
    config.worker_config["task_queue"] = TASK_QUEUE
    config.worker_config["workflows"] = [SweepWorkflow]
    config.worker_config["activities"] = [train_trial]
    config.worker_config["max_concurrent_activities"] = 1


# One trial per worker makes the burst easy to see: twelve trials start up to four GPU workers.
# Raise `max_concurrent_activities` or `max_containers` when adapting this to real workloads.


@app.function(
    gpu="T4",
    timeout=int(FUNCTION_TIMEOUT.total_seconds()),
    max_containers=4,
    secrets=[temporal_secret],
)
async def temporal_worker() -> None:
    from temporalio.common import WorkerDeploymentVersion
    from temporalio.worker_integrations.modal.function import run_worker

    await run_worker(
        WorkerDeploymentVersion(deployment_name=DEPLOYMENT_NAME, build_id=BUILD_ID),
        configure,
        modal_function_timeout=FUNCTION_TIMEOUT,
    )


# The control Function starts the workflow and waits for it. It runs on Modal so the
# Temporal credentials can stay in the Modal Secret rather than your local environment.


@app.function(timeout=600, secrets=[temporal_secret])
async def run_sweep(trial_count: int = 12) -> dict:
    from sweep_worker.definitions import SweepWorkflow
    from temporalio.client import Client

    client = await Client.connect(
        os.environ["TEMPORAL_ADDRESS"],
        namespace=os.environ["TEMPORAL_NAMESPACE"],
        api_key=os.environ["TEMPORAL_API_KEY"],
        tls=True,
    )
    started = time.monotonic()
    handle = await client.start_workflow(
        SweepWorkflow.run,
        trial_count,
        id=f"temporal-gpu-sweep-{uuid.uuid4().hex[:12]}",
        task_queue=TASK_QUEUE,
        execution_timeout=timedelta(minutes=10),
    )
    result = await handle.result()
    result["workflow_id"] = handle.id
    result["wall_seconds"] = time.monotonic() - started
    return result


@app.local_entrypoint()
def main(trial_count: int = 12) -> None:
    summary = run_sweep.remote(trial_count)

    print(f"workflow: {summary['workflow_id']}")
    for trial in summary["trials"]:
        print(
            f"trial {trial['index']:2d}: hidden_dim={trial['hidden_dim']:4d} "
            f"learning_rate={trial['learning_rate']:<5g} "
            f"validation_loss={trial['validation_loss']:.6f}"
        )

    best = summary["best"]
    print(
        f"best trial: {best['index']} "
        f"(hidden_dim={best['hidden_dim']}, learning_rate={best['learning_rate']:g}, "
        f"validation_loss={best['validation_loss']:.6f})"
    )
    print(f"wall time: {summary['wall_seconds']:.1f}s")
