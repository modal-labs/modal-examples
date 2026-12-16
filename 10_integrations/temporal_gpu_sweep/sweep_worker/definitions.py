import asyncio
import threading
import time
from dataclasses import asdict, dataclass
from datetime import timedelta

from temporalio import activity, workflow
from temporalio.common import RetryPolicy, VersioningBehavior
from temporalio.exceptions import ApplicationError


@dataclass(frozen=True)
class TrialConfig:
    index: int
    hidden_dim: int
    learning_rate: float
    seed: int


@dataclass(frozen=True)
class TrialResult:
    index: int
    hidden_dim: int
    learning_rate: float
    validation_loss: float
    seconds: float


def _train_trial(config: TrialConfig, stop_requested: threading.Event) -> TrialResult:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("train_trial requires a GPU")

    started = time.perf_counter()
    device = torch.device("cuda")

    torch.manual_seed(0)
    x_train = torch.randn(16_384, 256, device=device)
    true_weights = torch.randn(256, 1, device=device)
    y_train = x_train @ true_weights + 0.05 * torch.randn(16_384, 1, device=device)
    x_val = torch.randn(4_096, 256, device=device)
    y_val = x_val @ true_weights + 0.05 * torch.randn(4_096, 1, device=device)

    torch.manual_seed(config.seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(256, config.hidden_dim),
        torch.nn.GELU(),
        torch.nn.Linear(config.hidden_dim, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    loss_fn = torch.nn.MSELoss()

    for _ in range(1_500):
        if stop_requested.is_set():
            raise RuntimeError("training cancelled")
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()

    with torch.no_grad():
        validation_loss = loss_fn(model(x_val), y_val).item()

    seconds = time.perf_counter() - started
    activity.logger.info(
        "trial %s finished with validation loss %.6f in %.1fs",
        config.index,
        validation_loss,
        seconds,
    )
    return TrialResult(
        index=config.index,
        hidden_dim=config.hidden_dim,
        learning_rate=config.learning_rate,
        validation_loss=validation_loss,
        seconds=seconds,
    )


@activity.defn
async def train_trial(config: TrialConfig) -> TrialResult:
    stop_requested = threading.Event()
    try:
        return await asyncio.to_thread(_train_trial, config, stop_requested)
    except asyncio.CancelledError:
        stop_requested.set()
        raise


@workflow.defn(versioning_behavior=VersioningBehavior.PINNED)
class SweepWorkflow:
    @workflow.run
    async def run(self, trial_count: int) -> dict:
        if trial_count < 1:
            raise ApplicationError("trial_count must be positive")

        hidden_dims = [256, 512, 768, 1024]
        learning_rates = [0.001, 0.003, 0.01]
        configs = [
            TrialConfig(
                index=index,
                hidden_dim=hidden_dims[index % len(hidden_dims)],
                learning_rate=learning_rates[
                    (index // len(hidden_dims)) % len(learning_rates)
                ],
                seed=1_000 + index,
            )
            for index in range(trial_count)
        ]

        results = await asyncio.gather(
            *[
                workflow.execute_activity(
                    train_trial,
                    config,
                    start_to_close_timeout=timedelta(minutes=3),
                    retry_policy=RetryPolicy(maximum_attempts=2),
                )
                for config in configs
            ]
        )
        best = min(results, key=lambda result: result.validation_loss)
        return {
            "best": asdict(best),
            "trials": [asdict(result) for result in results],
        }
