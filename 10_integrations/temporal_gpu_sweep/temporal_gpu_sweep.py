# ---
# cmd: ["python", "10_integrations/temporal_gpu_sweep/temporal_gpu_sweep.py"]
# lambda-test: false  # missing-secret
# ---

# # Burst Temporal workers onto GPUs with Modal

# [Temporal Serverless Workers on Modal](https://docs.temporal.io/serverless-workers/modal)
# let Temporal Cloud start Modal Functions when workflow and activity tasks need capacity.
# This example uses that integration to run a small PyTorch hyperparameter sweep:
# Temporal durably fans out the trials, and Modal supplies GPU workers only while work is waiting.

# The integration is in pre-release and requires Temporal Cloud access.
# Once access is enabled, connect your Modal workspace in Temporal Cloud under
# **Settings → Connections → Modal** and create a Modal Secret with your Temporal credentials:

# ```bash
# modal secret create temporal-cloud-credentials \
#   TEMPORAL_ADDRESS=<namespace>.tmprl.cloud:7233 \
#   TEMPORAL_NAMESPACE=<namespace> \
#   TEMPORAL_API_KEY=<api-key>
# ```

# Create the Secret in the Modal environment where you run this example.
# Then run the example with the single command shown above. It deploys the worker,
# registers the Temporal Worker Deployment if needed, starts the sweep, and prints the best trial.

import asyncio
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


# The control Function creates or updates the Temporal Worker Deployment, waits for the
# first worker invocation to register the task queue, starts the workflow, and waits for it.
# That keeps the repeatable demo to one command after the one-time Cloud setup above.


@app.function(timeout=600, secrets=[temporal_secret])
def run_sweep(trial_count: int = 12) -> dict:
    from sweep_worker.control import modal_identity, run

    environment, workspace_id = modal_identity()
    return asyncio.run(
        run(
            trial_count=trial_count,
            deployment_name=DEPLOYMENT_NAME,
            build_id=BUILD_ID,
            task_queue=TASK_QUEUE,
            app_name=APP_NAME,
            function_name="temporal_worker",
            environment=environment,
            workspace_id=workspace_id,
        )
    )


if __name__ == "__main__":
    with modal.enable_output():
        app.deploy()

    summary = run_sweep.remote(trial_count=12)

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
