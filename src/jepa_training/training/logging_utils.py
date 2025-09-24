import json
import logging
from os.path import join as pj
from os import makedirs
from typing import Optional

from omegaconf import DictConfig, OmegaConf


def get_logger(
    cfg: Optional[DictConfig] = None,
    local_rank: int = 0,
    rank: int = 0,
    log_from_all: bool = True,
    skip_config_logging: bool = False,
    debug_logging: bool = False,
) -> None:
    """
    Builds a logger for saving the modeling experiment.

    @param config: Namespace.
    @param string_logger: Helpful to only print data once in DDP.
    @param file_logger: Enable if this instance writes to a log file. (main process)
    @param log_name: Name of the file being written out.

    @return: logger.
    """

    handlers: list[logging.Handler] = []

    log_name = f"train_rank_{rank}.log" if log_from_all else "train.log"

    if cfg is not None and (log_from_all or rank == 0):
        path_dir = pj(cfg.paths.output_directory, "logging")
        makedirs(path_dir, exist_ok=True)
        log_path = pj(path_dir, log_name)
        handlers.append(logging.FileHandler(log_path))

    if local_rank in {0, "cpu"}:
        handlers.append(logging.StreamHandler())

    logging.basicConfig(
        level=(logging.DEBUG if debug_logging else logging.INFO) if local_rank == 0 else logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )

    if cfg is not None and not skip_config_logging:
        logging.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=4, sort_keys=False))
