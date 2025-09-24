import logging
from os import environ
from typing import Union, Optional

from hydra.utils import instantiate
from omegaconf import DictConfig
import torch

from jepa_training.models.base_model_class import BaseModel

__all__ = ["setup_device_mesh", "compute_device", "instantiate_model"]

logger = logging.getLogger(__name__)


def setup_device_mesh(cfg: DictConfig):
    tensor_parallel = cfg.get("tensor_parallel_rank", 1)
    hybrid_shard = cfg.get("enable_fsdp", False) and cfg.get("sharding_method", "FULL_SHARD") in {"HYBRID_SHARD", ""}

    node_size = int(environ.get("LOCAL_WORLD_SIZE", 8))
    world_size = int(environ["WORLD_SIZE"])
    replicate = world_size // node_size

    if tensor_parallel > 1 and hybrid_shard:
        return torch.distributed.device_mesh.init_device_mesh(
            "cuda",
            (replicate, node_size // tensor_parallel, tensor_parallel),
            mesh_dim_names=("replicate", "shard", "tensor_prallel"),
        )
    if tensor_parallel > 1:
        return torch.distributed.device_mesh.init_device_mesh(
            "cuda", (world_size // tensor_parallel, tensor_parallel), mesh_dim_names=("replicate", "tensor_prallel")
        )

    if hybrid_shard:
        return torch.distributed.device_mesh.init_device_mesh(
            "cuda", (replicate, node_size), mesh_dim_names=("replicate", "shard")
        )
    return torch.distributed.device_mesh.init_device_mesh("cuda", (replicate,), mesh_dim_names=("replicate",))


def compute_device(
    cfg: DictConfig,
) -> tuple[Union[int, str], Union[int, str], int, Optional[torch.distributed.device_mesh.DeviceMesh]]:
    distributed = all(x in environ for x in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    device_mesh: Optional[torch.distributed.device_mesh.DeviceMesh] = None

    if distributed:
        rank: Union[int, str] = int(environ["RANK"])
        local_rank: Union[int, str] = int(environ["LOCAL_RANK"])
        world_size: int = int(environ["WORLD_SIZE"])
        device_mesh = setup_device_mesh(cfg)

    elif torch.cuda.is_available():
        rank = local_rank = 0
        world_size = 1

    else:
        rank = local_rank = "cpu"
        world_size = 1

    return local_rank, rank, world_size, device_mesh


def _maybe_compile(cfg: DictConfig, model: torch.nn.Module):
    if hasattr(cfg, "compile_parameters"):
        logger.info("Compiling model!")

        if hasattr(model, "compile_fn"):
            model = model.compile_fn(**cfg.compile_parameters)  # type: ignore
        else:
            model = torch.compile(model, **cfg.compile_parameters)  # type: ignore

    return model


def instantiate_model(
    cfg: DictConfig,
    local_rank: int = 0,
    distributed: bool = False,
) -> BaseModel:
    if getattr(cfg.model, "autoresume", True):
        try:
            import importlib

            *module_path, model_class_name = cfg.model._target_.split(".")
            module = importlib.import_module(".".join(module_path))
            model_cls = getattr(module, model_class_name)
            model = model_cls.load_latest(
                num_training_steps=getattr(cfg.model, "num_training_steps", 200_000),
                path_to_weights=cfg.paths.output_directory,
                steps_per_epoch=cfg.hyperparameters.steps_per_epoch,
                gradient_accumulation=cfg.hyperparameters.gradient_accumulation,
                device=local_rank,
            ).to(local_rank)
            return _maybe_compile(cfg, model)

        except Exception as e:
            logger.info(f"Could not load any models. Exception {e} reached. Starting fresh.")

    model_function = instantiate(cfg.model)
    if not distributed:
        model = model_function(device=local_rank).to(local_rank)
        return _maybe_compile(cfg, model)

    # enable_fsdp = cfg.get("enable_fsdp", False)

    # TODO: DDP, FSDP, TP
