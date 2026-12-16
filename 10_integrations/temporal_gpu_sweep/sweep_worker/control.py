import asyncio
import base64
import json
import os
import time
import uuid
from datetime import timedelta
from pathlib import Path

from google.protobuf.field_mask_pb2 import FieldMask
from temporalio.api.compute.v1 import config_pb2, provider_pb2, scaler_pb2
from temporalio.api.deployment.v1 import message_pb2 as deployment_pb2
from temporalio.api.workflowservice.v1 import request_response_pb2 as service_pb2
from temporalio.client import Client
from temporalio.converter import DataConverter
from temporalio.service import RPCError, RPCStatusCode

# The Python SDK does not yet expose Worker Deployment management.
IDENTITY = "modal-examples-temporal-gpu-sweep"


def modal_identity() -> tuple[str, str]:
    token = os.environ.get("MODAL_IDENTITY_TOKEN")
    if token is None:
        token = Path(os.environ["MODAL_IDENTITY_TOKEN_FILE"]).read_text().strip()
    payload = token.split(".")[1]
    payload += "=" * (-len(payload) % 4)
    claims = json.loads(base64.urlsafe_b64decode(payload))
    return claims["environment_name"], claims["workspace_id"]


def compute_config(
    app_name: str,
    function_name: str,
    environment: str,
    workspace_id: str,
) -> tuple[config_pb2.ComputeConfig, config_pb2.ComputeConfigScalingGroup]:
    provider_details = {
        "app_name": app_name,
        "function_name": function_name,
        "environment": environment,
        "workspace_id": workspace_id,
    }
    group = config_pb2.ComputeConfigScalingGroup(
        provider=provider_pb2.ComputeProvider(
            type="modal-function",
            details=DataConverter.default.payload_converter.to_payload(
                provider_details
            ),
        ),
        scaler=scaler_pb2.ComputeScaler(
            type="no-sync",
            details=DataConverter.default.payload_converter.to_payload(
                {"scale_up_cooloff_ms": 0}
            ),
        ),
    )
    return config_pb2.ComputeConfig(scaling_groups={"default": group}), group


async def ensure_worker_deployment(
    client: Client,
    deployment_name: str,
    build_id: str,
    task_queue: str,
    app_name: str,
    function_name: str,
    environment: str,
    workspace_id: str,
) -> None:
    namespace = client.namespace
    service = client.workflow_service
    version = deployment_pb2.WorkerDeploymentVersion(
        deployment_name=deployment_name,
        build_id=build_id,
    )
    config, group = compute_config(app_name, function_name, environment, workspace_id)

    await service.validate_worker_deployment_version_compute_config(
        service_pb2.ValidateWorkerDeploymentVersionComputeConfigRequest(
            namespace=namespace,
            deployment_version=version,
            compute_config_scaling_groups={
                "default": config_pb2.ComputeConfigScalingGroupUpdate(
                    scaling_group=group
                )
            },
            identity=IDENTITY,
        )
    )

    try:
        await service.create_worker_deployment(
            service_pb2.CreateWorkerDeploymentRequest(
                namespace=namespace,
                deployment_name=deployment_name,
                identity=IDENTITY,
                request_id=str(uuid.uuid4()),
            )
        )
    except RPCError as error:
        if error.status != RPCStatusCode.ALREADY_EXISTS:
            raise

    try:
        await service.create_worker_deployment_version(
            service_pb2.CreateWorkerDeploymentVersionRequest(
                namespace=namespace,
                deployment_version=version,
                compute_config=config,
                identity=IDENTITY,
                request_id=str(uuid.uuid4()),
            )
        )
    except RPCError as error:
        if error.status != RPCStatusCode.ALREADY_EXISTS:
            raise
        await service.update_worker_deployment_version_compute_config(
            service_pb2.UpdateWorkerDeploymentVersionComputeConfigRequest(
                namespace=namespace,
                deployment_version=version,
                compute_config_scaling_groups={
                    "default": config_pb2.ComputeConfigScalingGroupUpdate(
                        scaling_group=group,
                        update_mask=FieldMask(
                            paths=[
                                "provider.type",
                                "provider.details",
                                "scaler.type",
                                "scaler.details",
                            ]
                        ),
                    )
                },
                identity=IDENTITY,
                request_id=str(uuid.uuid4()),
            )
        )

    deadline = time.monotonic() + 300
    while True:
        response = await service.describe_worker_deployment_version(
            service_pb2.DescribeWorkerDeploymentVersionRequest(
                namespace=namespace,
                deployment_version=version,
            )
        )
        if any(queue.name == task_queue for queue in response.version_task_queues):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Temporal worker did not register task queue {task_queue!r} within 5 minutes"
            )
        await asyncio.sleep(2)

    deployment = await service.describe_worker_deployment(
        service_pb2.DescribeWorkerDeploymentRequest(
            namespace=namespace,
            deployment_name=deployment_name,
        )
    )
    current = (
        deployment.worker_deployment_info.routing_config.current_deployment_version
    )
    if current.deployment_name != deployment_name or current.build_id != build_id:
        await service.set_worker_deployment_current_version(
            service_pb2.SetWorkerDeploymentCurrentVersionRequest(
                namespace=namespace,
                deployment_name=deployment_name,
                build_id=build_id,
                conflict_token=deployment.conflict_token,
                identity=IDENTITY,
            )
        )


async def run(
    trial_count: int,
    deployment_name: str,
    build_id: str,
    task_queue: str,
    app_name: str,
    function_name: str,
    environment: str,
    workspace_id: str,
) -> dict:
    client = await Client.connect(
        os.environ["TEMPORAL_ADDRESS"],
        namespace=os.environ["TEMPORAL_NAMESPACE"],
        api_key=os.environ["TEMPORAL_API_KEY"],
        tls=True,
    )
    await ensure_worker_deployment(
        client,
        deployment_name,
        build_id,
        task_queue,
        app_name,
        function_name,
        environment,
        workspace_id,
    )

    started = time.monotonic()
    handle = await client.start_workflow(
        "SweepWorkflow",
        trial_count,
        id=f"temporal-gpu-sweep-{uuid.uuid4().hex[:12]}",
        task_queue=task_queue,
        execution_timeout=timedelta(minutes=10),
    )
    result = await handle.result()
    result["workflow_id"] = handle.id
    result["wall_seconds"] = time.monotonic() - started
    return result
