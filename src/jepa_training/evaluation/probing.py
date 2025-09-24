import logging
from os import makedirs
from os.path import join as pj, dirname, basename as bn

import hydra
import torch

from torch_data_loading.audio.label_parser import probing_num_classes_mapping
from torch_data_loading.configs.config_class import DataConfig
from torch_data_loading.utils.io_utils import write_file

from jepa_training.models.probing import ProbingTrainer
from jepa_training.training.distributed_utils import compute_device
from jepa_training.training.logging_utils import get_logger

# Adds extras, such as multiply
from jepa_training.utils.omegaconf_helpers import OmegaConf, DictConfig

logger = logging.getLogger(__name__)
torch.set_float32_matmul_precision("high")
# torch.backends.cudnn.benchmark = True

# Set higher as some probes use flex attention with different sequence / embedding dimensions as well.
torch._dynamo.config.recompile_limit = 32
torch._dynamo.config.accumulated_recompile_limit = 1024

DEFAULT_PATH = "../configs/probing/"
DEFAULT_CONFIG_NAME = "probing_10s_ctx.yaml"


def read_hydra_config(config_path: str = DEFAULT_PATH, config_name: str = DEFAULT_CONFIG_NAME):
    with hydra.initialize(version_base=None, config_path=config_path):
        cfg = hydra.compose(config_name=config_name)
    OmegaConf.resolve(cfg)
    return cfg


@hydra.main(version_base=None, config_path=DEFAULT_PATH, config_name=DEFAULT_CONFIG_NAME)
def main(cfg: DictConfig):
    # Used as some configs are converted to dict objects.
    OmegaConf.resolve(cfg)
    assert all(
        cfg.dataset_name in x for x in (cfg.data.train.datasets, cfg.data.dev.datasets, cfg.data.test.datasets)
    ), "Dataset name not found in all partition datasets."

    cfg.paths.output_directory = pj(
        dirname(dirname(cfg.paths.path_to_model)),
        "probing",
        bn(cfg.paths.path_to_model).split(".")[0],
        cfg.dataset_name,
    )

    makedirs(cfg.paths.output_directory, exist_ok=True)
    write_file(cfg, pj(cfg.paths.output_directory, "training_config.yaml"), "yaml")

    local_rank, rank, world_size, device_mesh = compute_device(cfg.distributed)
    get_logger(cfg, local_rank, rank, **cfg.paths.get("logging_parameters", {}))

    with torch.device(local_rank):

        data_config = DataConfig(cfg.data)

        train_data_loader = data_config.create_data_loader(partition="train", dataset_names=(cfg.dataset_name,))
        logger.info(f"Train data loader:\n{train_data_loader}")

        dev_data_loader = data_config.create_data_loader(partition="dev", dataset_names=(cfg.dataset_name,))
        logger.info(f"Dev data loader:\n{dev_data_loader}")

        test_data_loader = data_config.create_data_loader(partition="test", dataset_names=(cfg.dataset_name,))
        logger.info(f"Test data loader:\n{test_data_loader}")

        model = ProbingTrainer.load(
            cfg.paths.path_to_model,
            dataset_name=cfg.dataset_name,
            num_classes=probing_num_classes_mapping[cfg.dataset_name],
            device=local_rank,
        ).to(local_rank)

        if hasattr(cfg, "compile_parameters"):
            logger.info("Compiling model!")
            model.compile_fn(**cfg.compile_parameters)

        logging.info(f"Model:\n{model}")

        if hasattr(cfg, "preprocessor"):
            preprocessor_module = hydra.utils.instantiate(cfg.preprocessor)(device=local_rank)
            logger.info(f"Preprocessor:\n{preprocessor_module}")
            preprocessor = (
                preprocessor_module.pre_process if hasattr(preprocessor_module, "pre_process") else preprocessor_module
            )
        else:
            preprocessor = None

    model.training_loop(
        optimizer=None,
        lr_scheduler=None,
        train_data_loader=train_data_loader,
        dev_data_loader=dev_data_loader,
        preprocessor=preprocessor,
        save_path=cfg.paths.output_directory,
        steps_per_epoch=cfg.hyperparameters.get("steps_per_epoch", 4_000),
        dev_steps_per_epoch=cfg.hyperparameters.get("dev_steps_per_epoch", 400),
        num_epochs=cfg.hyperparameters.get("num_epochs", 20),
        gradient_accumulation=1,
        gradient_clipping=cfg.hyperparameters.get("gradient_clipping", None),
        tensorboard_logger="N/A",
        run_dev_epoch=True,
    )

    model.test_epoch(
        test_data_loader,
        preprocessor,
        steps_per_epoch=torch.inf,
    )


if __name__ == "__main__":
    main()
