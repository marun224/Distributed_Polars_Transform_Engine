"""Attach to Ray: local cluster, existing cluster (``address="auto"``) or Ray Client (``ray://``)."""

from __future__ import annotations

from typing import Any

from polaray.config import ExecutionSettings, RaySettings
from polaray.observability.logging import get_logger

log = get_logger(__name__)


def ensure_ray(settings: RaySettings, execution: ExecutionSettings) -> bool:
    """Initialize Ray if needed. Returns True when this call started (and so owns) Ray."""
    import ray

    if ray.is_initialized():
        return False
    runtime_env: dict[str, Any] = dict(settings.runtime_env)
    env_vars = {
        # one Polars thread pool per task, sized to the CPUs the task reserved
        "POLARS_MAX_THREADS": str(execution.task_cpus),
        **runtime_env.get("env_vars", {}),
    }
    runtime_env["env_vars"] = env_vars
    kwargs: dict[str, Any] = {
        "namespace": settings.namespace,
        "runtime_env": runtime_env,
        "log_to_driver": True,
        "ignore_reinit_error": True,
    }
    address = settings.address
    if address in (None, "", "local"):
        kwargs["num_cpus"] = settings.num_cpus
        kwargs["include_dashboard"] = settings.include_dashboard
        if settings.object_store_memory_bytes:
            kwargs["object_store_memory"] = settings.object_store_memory_bytes
        mode = "local"
    else:
        kwargs["address"] = address
        mode = "client" if address.startswith("ray://") else "cluster"
    ray.init(**kwargs)
    log.info("ray_initialized", mode=mode, resources=ray.cluster_resources())
    return True


def cluster_cpus() -> int:
    import ray

    return max(1, int(ray.cluster_resources().get("CPU", 1)))
