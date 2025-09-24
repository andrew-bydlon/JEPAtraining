import logging
from os import makedirs
from os.path import join as pj, exists

import hydra
import torch

from torch_data_loading.configs.config_class import DataConfig
from torch_data_loading.utils.io_utils import read_file, write_file

from jepa_training.training.distributed_utils import compute_device, instantiate_model
from jepa_training.training.logging_utils import get_logger

# Adds extras, such as multiply
from jepa_training.utils.omegaconf_helpers import OmegaConf, DictConfig
from jepa_training.utils.torch_typing import store_as_dtype

logger = logging.getLogger(__name__)

# torch.set_float32_matmul_precision("high")
# This seems to cause issues with flex attention (e.g. illegal memory access).
# torch.backends.cudnn.benchmark = True

DEFAULT_PATH = "../configs/jepa/"
DEFAULT_CONFIG_NAME = "jepa_medium_full_attention_10s.yaml"


def read_hydra_config(config_path: str = DEFAULT_PATH, config_name: str = DEFAULT_CONFIG_NAME):
    with hydra.initialize(version_base=None, config_path=config_path):
        cfg = hydra.compose(config_name=config_name)
    OmegaConf.resolve(cfg)
    return cfg


@hydra.main(version_base=None, config_path=DEFAULT_PATH, config_name=DEFAULT_CONFIG_NAME)
def main(cfg: DictConfig):
    # Used as some configs are converted to dict objects.
    OmegaConf.resolve(cfg)
    makedirs(cfg.paths.output_directory, exist_ok=True)
    write_file(cfg, pj(cfg.paths.output_directory, "training_config.yaml"), "yaml")

    local_rank, rank, world_size, device_mesh = compute_device(cfg.distributed)
    get_logger(cfg, local_rank, rank, **cfg.paths.get("logging_parameters", {}))

    with torch.device(local_rank):
        data_config = DataConfig(cfg.data)

        train_data_loader = data_config.create_data_loader(partition="train")
        logger.info(f"Train data loader:\n{train_data_loader}")

        dev_data_loader = data_config.create_data_loader(partition="dev")
        logger.info(f"Dev data loader:\n{dev_data_loader}")

        model = instantiate_model(cfg, local_rank)
        logger.info(f"Model: {model}")
        if hasattr(model, "log_number_parameters"):
            model.log_number_parameters()
        else:
            logger.info(f"Number of Parameters: {sum(p.numel() for p in model.parameters())}")

        opt_class = hydra.utils.instantiate(cfg.optimizer)
        optimizer = model.get_optimizer(opt_class)

        opt_path = pj(cfg.paths.output_directory, "model_weights", "optimizer_states.pt")
        if exists(opt_path):
            try:
                opt_states = read_file(opt_path, weights_only=False, device=local_rank)
                optimizer.load_state_dict(store_as_dtype(opt_states, dtype=torch.float32))
                logger.info("Successfully loaded optimizer states!")
            except Exception as e:
                logger.info(f"Failed to laod existing optimizer states. Starting fresh. Exception {e} reached.")
        else:
            logger.info("No optimizer states are available. Continuing.")

        logger.info(f"Model: {optimizer}")

        lr_scheduler = hydra.utils.instantiate(cfg.scheduler)(optimizer=optimizer, last_epoch=model.current_step - 1)

        if hasattr(cfg, "preprocessor"):
            preprocessor_module = hydra.utils.instantiate(cfg.preprocessor)(device=local_rank)
            logger.info(f"Preprocessor: {preprocessor_module}")
            preprocessor = getattr(preprocessor_module, "pre_process", preprocessor_module)
        else:
            preprocessor = None

    extra_args = dict(
        steps_per_epoch=cfg.hyperparameters.get("steps_per_epoch", 40_000),
        dev_steps_per_epoch=cfg.hyperparameters.get("dev_steps_per_epoch", 2_000),
        num_epochs=cfg.hyperparameters.get("num_epochs", 20),
        gradient_accumulation=cfg.hyperparameters.get("gradient_accumulation", 1),
        gradient_clipping=cfg.hyperparameters.get("gradient_clipping", None),
        run_dev_epoch=cfg.hyperparameters.get("run_dev_epoch", True),
    )
    logger.info(f"Extra training arguments:\n{extra_args}")

    model.training_loop(
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        train_data_loader=train_data_loader,
        dev_data_loader=dev_data_loader,
        preprocessor=preprocessor,
        save_path=cfg.paths.output_directory,
        **extra_args,
    )


if __name__ == "__main__":
    main()
