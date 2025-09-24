from collections import deque
from contextlib import nullcontext
from functools import cached_property
import logging
from os.path import join as pj, exists, dirname
from os import makedirs
from time import perf_counter
from typing import Callable, Optional, Iterable, Sequence, Iterator, Literal

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, float32, bfloat16
from torch.nn import Module, Parameter
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.amp import GradScaler
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.utils.tensorboard import SummaryWriter

from torch_data_loading.utils.data_loading_output_class import DataLoadingOutput
from torch_data_loading.utils.io_utils import read_file, write_file

from jepa_training.optimization.simple_loss_aggregator import LossAggregator
from jepa_training.utils.torch_typing import store_as_dtype

from .transformer_components.pos_embeddings import RopeBase

__all__ = ["BaseModel", "ScalerTypes"]

logger = logging.getLogger(__name__)
NestedTensor = torch.nested._internal.nested_tensor.NestedTensor
ScalerTypes = Optional[GradScaler | ShardedGradScaler]


class dequeAgg(deque):
    def mean(self) -> float:
        return sum(self) / len(self)

    def tensor_mean(self) -> float:
        return torch.stack(list(self)).float().mean().item()

    def list_mean(self) -> list[float]:
        return [sum(a) / len(self) for a in zip(*self)]

    def list_tensor_mean(self) -> list[float]:
        return [torch.stack(a).detach().float().mean().item() for a in zip(*self)]


class BaseModel(Module):
    transformer_layer_cls: set = set()
    maxlen: int = 100
    epoch: int = 0

    save_path: str

    def __init__(
        self,
        cfg,
        loss_fn: Optional[Callable] = None,
        autocast_dtype: torch.dtype = bfloat16,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = float32,
        minimal_scaling_factor: int = 1,
        current_epoch: int = 1,
        current_step: int = 0,
        num_training_steps: int = 200_000,
        metric_names: tuple[str, ...] = tuple(),
        loss_improvement_success_criterion: float = 1e-3,
        **_kwargs,
    ):
        """_summary_

        Args:
            cfg (_type_): Config data class. Will vary by model.
            loss_fn (Optional[Callable], optional): A function to compute loss.
                Defaults to SmoothL1Loss if None. Defaults to None.
            autocast_dtype (torch.dtype, optional): Defaults to bfloat16.
            device (t_device, optional): For factory_kwarg intialization. Defaults to t_device("cpu").
            dtype (t_dtype, optional): For factory_kwarg intialization. Defaults to float32.
            minimal_scaling_factor (int, optional): Addresses an issue in the torch gradient scaler,
                allowing sub 1 scales. Defaults to 1.
            current_epoch (int, optional): For loading from a specific point. Defaults to 1.
            current_step (int, optional): For loading from a specific point. Defaults to 0.
            num_training_steps (int, optional): Some models include curriculum learning, and this produces
                the progress meter. Defaults to 200_000.
            metric_names (tuple[str, ...], optional): For logging purposes, what stats are tracked.
                Defaults to tuple().
        """
        super().__init__()
        self.config = cfg

        if loss_fn is None:
            self.loss_fn: Callable = torch.nn.SmoothL1Loss(reduction="none")
        else:
            self.loss_fn = loss_fn
            assert hasattr(self.loss_fn, "reduction"), "Got loss_fn without required `reduction` variable."
            self.loss_fn.reduction = "none"

        self.autocast_dtype: torch.dtype = autocast_dtype
        self.autocast_enabled: bool = autocast_dtype != float32

        self.minimal_scaling_factor = minimal_scaling_factor

        self.current_epoch = current_epoch
        self.current_step = current_step
        self.num_training_steps = num_training_steps

        self.data_time_queue: dequeAgg = dequeAgg(maxlen=self.maxlen)
        self.model_time_queue: dequeAgg = dequeAgg(maxlen=self.maxlen)

        self.loss_aggregator = LossAggregator(device=device, dtype=dtype)
        self.grad_norm_queue = dequeAgg(maxlen=self.maxlen)
        self.best_dev_loss: dict[int | Literal["best"], dict[str, float]] = dict()

        self.train_metrics_queue: dict[str, dequeAgg] = {k: dequeAgg(maxlen=self.maxlen) for k in metric_names}
        self.dev_metrics_queue: dict[str, dequeAgg] = {k: dequeAgg() for k in metric_names}

        self.loss_improvement_success_criterion = loss_improvement_success_criterion

    def extra_repr(self) -> str:
        return "\n".join(
            [
                f"Number Training Steps: {self.num_training_steps}",
                f"Current Epoch: {self.current_epoch}",
                f"Current Step: {self.current_step}",
            ]
        )

    @property
    def metrics(self):
        return self.train_metrics_queue if self.training else self.dev_metrics_queue

    def reset_metrics(self) -> None:
        self.data_time_queue.clear()
        self.model_time_queue.clear()
        self.grad_norm_queue.clear()

        self.loss_aggregator.reset()
        (v.clear() for v in self.metrics.values())

    @cached_property
    def autocast(self) -> torch.autocast:
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype, enabled=self.autocast_enabled)

    def get_grad_scaler(self):
        if not self.autocast_enabled:
            return None
        elif torch.distributed.is_initialized():
            return ShardedGradScaler()
        else:
            return GradScaler()

    @cached_property
    def grad_scaler(self):
        return self.get_grad_scaler()

    @property
    def _trainable_named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        return self.named_parameters()

    @property
    def _trainable_parameters(self) -> Iterator[Parameter]:
        return self.parameters()

    def _get_decay_parameters(
        self, types: Sequence[str] = ("_norm", ".bias", "_token")
    ) -> tuple[list[str], list[Parameter], list[str], list[Parameter]]:
        nd_parameter_names, nd_parameters = [], []
        d_parameter_names, d_parameters = [], []
        for n, m in self._trainable_named_parameters:
            if any(mt in n for mt in types):
                nd_parameter_names.append(n)
                nd_parameters.append(m)
            else:
                d_parameter_names.append(n)
                d_parameters.append(m)
        return nd_parameter_names, nd_parameters, d_parameter_names, d_parameters

    def get_optimizer(self, opt_class, **kwargs) -> Optimizer:
        nd_names, no_decay, d_names, decay = self._get_decay_parameters()

        logging.debug(f"Parameters without weight decay: {nd_names}")
        logging.info(f"# Trainable Parameters without weight decay: {self._parameter_count(no_decay)[1]}")

        logging.debug(f"Parameters with weight decay: {d_names}")
        logging.info(f"# Trainable Parameters with weight decay: {self._parameter_count(decay)[1]}")

        params = [
            {
                "params": decay,
            },
            {"params": no_decay, "weight_decay": 0.0, "WD_exclude": True},
        ]
        return opt_class(params=params, **kwargs)

    def get_tensorboard(self, tb_writer_path: str) -> SummaryWriter:
        return SummaryWriter(log_dir=tb_writer_path)

    def no_sync_context(self, update_gradients: bool = True):
        if hasattr(self, "no_sync") and not update_gradients:
            return self.no_sync()  # type: ignore

        return nullcontext()

    @staticmethod
    def _parameter_count(model: Module | list[Parameter]) -> tuple[int, int]:
        params = model.parameters() if isinstance(model, Module) else model
        total, trainable = 0, 0
        for p in params:
            count = p.numel()
            total += count
            if p.requires_grad:
                trainable += count
        return total, trainable

    def log_number_parameters(self) -> None:
        total, trainable = self._parameter_count(self)
        logger.info(f"Model parameters: {total} of which {trainable} are trainable.\n")

    def forward(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor] = None,
        document_lengths: Optional[NestedTensor] = None,
        **_kwargs,
    ):
        # Returns unaggregated loss tensor, and any metrics for tracking.
        # tuple[Tensor, dict[str, float]]
        raise NotImplementedError(f"It is required to implement the forward function for {self.__class__.__name__}.")

    def _get_loss(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor] = None,
        document_lengths: Optional[NestedTensor] = None,
        *args,
        **kwargs,
    ) -> tuple[Optional[Tensor], dict[str, float]]:
        with self.autocast:
            unaggregated_loss, metrics_dict = self(inputs, attention_mask, document_lengths, *args, **kwargs)
            if self.training:
                loss = self.loss_aggregator(unaggregated_loss)
            else:
                self.loss_aggregator.update(unaggregated_loss)
                loss = None

        return loss, metrics_dict

    def _clip_grads(self, gradient_clipping) -> Tensor:
        # For FSDP: https://github.com/pytorch/pytorch/issues/72548
        if hasattr(self, "clip_grad_norm_"):
            return self.clip_grad_norm_(max_norm=gradient_clipping)  # type: ignore
        else:
            return torch.nn.utils.clip_grad_norm_(self._trainable_parameters, max_norm=gradient_clipping)

    def _calculate_grad_norm(self) -> Tensor:
        params = [p for p in self._trainable_parameters if p.grad is not None]
        return torch.nn.utils.clip_grad._get_total_norm(params)

    def _apply_scaler_and_optimize(
        self, loss: Tensor, optimizer: Optimizer, scheduler: LRScheduler, gradient_clipping: Optional[float] = None
    ) -> None:

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            assert loss is not None

            if gradient_clipping:
                self.grad_scaler.unscale_(optimizer)
                self.grad_norm_queue.append(self._clip_grads(gradient_clipping))
            else:
                self.grad_norm_queue.append(self._calculate_grad_norm())

            self.grad_scaler.step(optimizer)
            self.grad_scaler.update()
            """
            if self.grad_scaler._scale is not None:
                self.grad_scaler._scale = torch.clamp(self.grad_scaler._scale, min=self.minimal_scaling_factor)
            """

        else:
            loss.backward()
            if gradient_clipping:
                self.grad_norm_queue.append(self._clip_grads(gradient_clipping))
            else:
                self.grad_norm_queue.append(self._calculate_grad_norm())
            optimizer.step()

        scheduler.step()
        optimizer.zero_grad()

    @staticmethod
    def _to_readable_time(time_in_seconds: float) -> str:
        hours = int(time_in_seconds // 3600)
        minutes = int((time_in_seconds - hours * 3600) // 60)
        seconds = int(time_in_seconds - hours * 3600 - minutes * 60)
        return f"{hours:02}:{minutes:02}:{seconds:02} HH:MM:SS"

    def train_step(
        self,
        *args,
        optimizer: Optimizer,
        lr_scheduler: LRScheduler,
        update_gradients: bool = True,
        gradient_clipping: Optional[float] = None,
        **kwargs,
    ) -> tuple[Tensor, dict[str, float]]:

        loss, metrics = self._get_loss(*args, **kwargs)
        assert loss is not None, "Loss needs to be emitted during the train step. Got None instead."

        if update_gradients:
            self._apply_scaler_and_optimize(loss, optimizer, lr_scheduler, gradient_clipping)
        # Gradient accumulation logic
        elif self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
        else:
            loss.backward()

        return loss, metrics

    def dev_step(
        self,
        *args,
        **kwargs,
    ) -> tuple[Optional[Tensor], dict[str, float]]:
        return self._get_loss(*args, **kwargs)

    def test_step(
        self,
        *args,
        **kwargs,
    ) -> tuple[Optional[Tensor], dict[str, float]]:
        return self._get_loss(*args, **kwargs)

    def data_handler(self, data: DataLoadingOutput) -> tuple[Tensor, Optional[Tensor], Optional[NestedTensor]]:
        return data.input_features, data.attention_mask, data.document_lengths

    def metrics_handler(self, metrics: dict[str, float]):
        for k, v in metrics.items():
            self.metrics[k].append(v)

    def loss_handler(self, loss: Optional[Tensor]):
        pass

    def start_of_train_epoch(self) -> None:
        self.train()

    def end_of_train_epoch(self) -> None:
        self.reset_metrics()

    def train_epoch(
        self,
        optimizer: Optimizer,
        lr_scheduler: LRScheduler,
        data_loader: Iterable,
        preprocessor: Optional[Module],
        tensorboard_logger: SummaryWriter,
        steps_per_epoch: int = 40_000,
        gradient_accumulation: int = 1,
        gradient_clipping: Optional[float] = None,
        logging_frequency: int = 100,
    ) -> int:

        self.start_of_train_epoch()
        data_st, step = perf_counter(), 0

        self.log_header()
        for step, data in enumerate(data_loader, 1):
            update_gradients = step % gradient_accumulation == 0
            self.data_time_queue.append(perf_counter() - data_st)

            model_st = perf_counter()
            if preprocessor is not None:
                data = preprocessor(data)

            with self.no_sync_context(update_gradients):
                loss, metrics = self.train_step(
                    *self.data_handler(data),
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    update_gradients=update_gradients,
                    gradient_clipping=gradient_clipping,
                )

            self.model_time_queue.append(perf_counter() - model_st)
            self.loss_handler(loss)
            self.metrics_handler(metrics)

            accum_step = step / gradient_accumulation

            if accum_step % (logging_frequency * 50) == 0:
                self.log_header()

            if accum_step % logging_frequency == 0:
                self.log(
                    self.epoch,
                    int(accum_step),
                    lr_scheduler,
                    steps_per_epoch,
                    tensorboard_logger,
                )

            if accum_step == steps_per_epoch:
                break

            data_st = perf_counter()

        if accum_step % logging_frequency:
            logger.info(f"Final Train metrics for Epoch {self.epoch}:")
            self.log_header()
            self.log(
                self.epoch,
                int(accum_step),
                lr_scheduler,
                steps_per_epoch,
                tensorboard_logger,
            )
        else:
            logger.info(f"Final Train metrics for Epoch {self.epoch}:  ^^^^^")

        self.end_of_train_epoch()
        return step

    def start_of_dev_epoch(self) -> None:
        self.eval()

    def record_dev_metrics(self) -> None:
        dev_loss = self.loss_aggregator.compute().item()
        dev_metrics = {k: v.mean() for k, v in self.metrics.items()}

        current_best = self.best_dev_loss["best"]["loss"] if "best" in self.best_dev_loss else torch.inf
        self.best_dev_loss[self.epoch] = dict(loss=dev_loss, **dev_metrics)

        if dev_loss <= current_best - self.loss_improvement_success_criterion:
            self.best_dev_loss["best"] = self.best_dev_loss[self.epoch]
            logging.info(f"Model at epoch {self.epoch} improved from {current_best:.5g} to {dev_loss:.5g}.")
        else:
            logging.info(
                f"Model at epoch {self.epoch} did NOT improve sufficiently. "
                f"Best loss is {current_best:.5g} vs. current loss {dev_loss:.5g}."
            )

    def end_of_dev_epoch(self) -> None:
        self.record_dev_metrics()
        self.reset_metrics()

    def dev_core(
        self,
        data_loader: Iterable,
        preprocessor: Optional[Module],
        tensorboard_logger: Optional[SummaryWriter],
        steps_per_epoch: int = 40_000,
        logging_frequency: int = 100,
        log_string: str = "Dev",
    ) -> None:
        data_st = perf_counter()

        self.log_header()
        for step, data in enumerate(data_loader, 1):
            self.data_time_queue.append(perf_counter() - data_st)

            model_st = perf_counter()
            if preprocessor is not None:
                data = preprocessor(data)

            with self.no_sync_context(False):
                with torch.inference_mode():
                    loss, metrics = self.dev_step(*self.data_handler(data))

            self.model_time_queue.append(perf_counter() - model_st)
            self.loss_handler(loss)
            self.metrics_handler(metrics)

            if step % (logging_frequency * 100) == 0:
                self.log_header()

            if step % logging_frequency == 0:
                self.log(
                    self.epoch,
                    step,
                    None,
                    steps_per_epoch,
                    tensorboard_logger,
                )

            # Should be handled by the dataloader class ideally.
            if step == steps_per_epoch:
                break

            data_st = perf_counter()

        if step % logging_frequency:
            logger.info(f"Final {log_string} metrics for Epoch {self.epoch}:")
            self.log_header()
            self.log(
                self.epoch,
                int(step),
                None,
                steps_per_epoch,
                tensorboard_logger,
            )
        else:
            logger.info(f"Final {log_string} metrics for Epoch {self.epoch} are listed above ^^^^^.")

    def dev_epoch(
        self,
        data_loader: Iterable,
        preprocessor: Optional[Module],
        tensorboard_logger: Optional[SummaryWriter],
        steps_per_epoch: int = 40_000,
        logging_frequency: int = 100,
    ) -> None:
        self.start_of_dev_epoch()
        self.dev_core(data_loader, preprocessor, tensorboard_logger, steps_per_epoch, logging_frequency, "Dev")
        self.end_of_dev_epoch()

    def start_of_test_epoch(self) -> None:
        self.eval()

    def record_test_metrics(self) -> None:
        pass

    def end_of_test_epoch(self) -> None:
        self.record_test_metrics()
        self.reset_metrics()

    def test_epoch(
        self,
        data_loader: Iterable,
        preprocessor: Optional[Module],
        steps_per_epoch: int = 40_000,
        logging_frequency: int = 100,
    ) -> None:
        self.start_of_test_epoch()
        # Basically the same logic.
        self.dev_core(data_loader, preprocessor, None, steps_per_epoch, logging_frequency, log_string="Test")
        self.end_of_test_epoch()

    def start_of_loop(self) -> None:
        logger.info(f"Starting {self.__class__.__name__} training loop!")

    def early_stop_loop(self) -> bool:
        return False

    def end_of_loop(self) -> None:
        pass

    def training_loop(
        self,
        optimizer: Optimizer,
        lr_scheduler: LRScheduler,
        train_data_loader: Iterable,
        dev_data_loader: Iterable,
        preprocessor: Optional[Module],
        save_path: str,
        steps_per_epoch: int = 40_000,
        num_epochs: int = 20,
        gradient_accumulation: int = 1,
        gradient_clipping: Optional[float] = None,
        run_dev_epoch: bool = False,
        dev_steps_per_epoch: int = 4_000,
        logging_frequency: int = 100,
        tensorboard_logger: Optional[SummaryWriter] = None,
    ) -> None:
        self.save_path = save_path

        makedirs(save_path, exist_ok=True)
        self.start_of_loop()

        if tensorboard_logger is None:
            tb_logs = pj(save_path, "tensorboard_log")
            makedirs(tb_logs, exist_ok=True)
            tensorboard_logger = self.get_tensorboard(tb_logs)

        for self.epoch in range(self.current_epoch, num_epochs + 1):
            self.current_epoch = self.epoch
            logger.info(f"Starting Train Epoch {self.epoch}.")
            epoch_st = perf_counter()

            steps = self.train_epoch(
                optimizer,
                lr_scheduler,
                train_data_loader,
                preprocessor,
                tensorboard_logger,
                steps_per_epoch,
                gradient_accumulation,
                gradient_clipping,
                logging_frequency,
            )

            weights_dir = pj(save_path, "model_weights")
            path = self.save(weights_dir, self.epoch, steps)
            opt_path = self.save_optimizer(weights_dir, optimizer)

            logger.info(f"Model saved to path {path}.\nOptimizer saved to path {opt_path}")

            if run_dev_epoch:
                logger.info(f"Starting Validation Epoch {self.epoch}.")
                self.dev_epoch(
                    dev_data_loader,
                    preprocessor,
                    tensorboard_logger,
                    dev_steps_per_epoch,
                    logging_frequency,
                )
                write_file(self.best_dev_loss, pj(save_path, "logging", "best_dev_metrics.json"))

            total_time = perf_counter() - epoch_st

            logger.info(
                "\n".join(
                    [
                        f"Epoch {self.epoch} complete in {self._to_readable_time(total_time)}.",
                        "Estimated time to completion: "
                        f"{self._to_readable_time(total_time * (num_epochs - self.epoch))}",
                    ]
                )
            )

            if self.early_stop_loop():
                break

        self.end_of_loop()

    @cached_property
    def rank(self) -> int:
        if not torch.distributed.is_initialized():
            return 0

        return torch.distributed.get_rank()

    @cached_property
    def log_list(self) -> list[str]:
        metric_keys = [k.replace("_", " ").title() for k in self.metrics]
        return ["Epoch", "Step", "Loss", "LR", "Weight Decay", "Grad Norm", *metric_keys, "Data Time", "Model Time"]

    @cached_property
    def log_length(self) -> int:
        return max(max(len(s) for s in self.log_list), 8)

    def log_float(self, float_val: float) -> str:
        float_str = f"{float_val:.6g}"
        float_str += " " * (self.log_length - len(float_str))
        return f"|| {float_str} "

    def pad_log_list(self, log_list: list[str | float]) -> str:
        return (
            "".join(
                [
                    (f'|| {s}{" " * (self.log_length - len(s))} ' if isinstance(s, str) else self.log_float(s))
                    for s in log_list
                ]
            )
            + "||"
        )

    def log_header(self):
        strings = [s + " " * (self.log_length - len(s)) for s in self.log_list]
        logger.info("|| " + " || ".join(strings) + " ||")

    def log(
        self,
        epoch: int,
        step: int,
        scheduler: Optional[LRScheduler],
        steps_per_epoch: int,
        tensorboard_logger: Optional[SummaryWriter],
    ) -> None:
        epoch_string, step_string = str(epoch), str(step)

        data_time = self.data_time_queue.mean()
        model_time = self.model_time_queue.mean()

        metrics = {k: v.mean() for k, v in self.metrics.items()}
        loss = self.loss_aggregator.compute().item()

        lr: float | Literal["N/A"] = scheduler.get_last_lr()[0] if scheduler is not None else "N/A"
        wd: float | Literal["N/A"] = (
            scheduler.get_last_wd()[0] if scheduler is not None and hasattr(scheduler, "get_last_wd") else "N/A"
        )
        grad_norm = self.grad_norm_queue.tensor_mean() if self.training else "N/A"

        logger.info(
            self.pad_log_list(
                [epoch_string, step_string, loss, lr, wd, grad_norm, *list(metrics.values()), data_time, model_time]
            )
        )

        if tensorboard_logger is not None:
            header = "Train" if self.training else "Validation"
            point = (epoch - 1) * steps_per_epoch + step
            metric_point = point if self.training else epoch

            tensorboard_logger.add_scalar(f"{header}/Loss", loss, metric_point)
            if isinstance(lr, float):
                tensorboard_logger.add_scalar(f"{header}/Learning Rate", lr, point)
            if isinstance(wd, float):
                tensorboard_logger.add_scalar(f"{header}/Weight Decay", wd, point)
            if isinstance(grad_norm, float):
                tensorboard_logger.add_scalar(f"{header}/Gradient Norm", grad_norm, point)
            tensorboard_logger.add_scalar(f"{header}/Data Loading Time per Step", data_time, point)
            tensorboard_logger.add_scalar(f"{header}/Model Train Time per Step", model_time, point)
            for k, v in metrics.items():
                tensorboard_logger.add_scalar(f"{header}/{k.replace('_', ' ').title()}", v, metric_point)

    @staticmethod
    def fix_rope(module: Module, device: t_device = t_device("cpu")):
        if isinstance(module.rope_module, RopeBase):
            module.rope_module.device = device
            module.rope_module.rope_init()

    @staticmethod
    def paths(
        *, model_path: Optional[str] = None, path: Optional[str] = None, epoch: int = 1, step: int = 1
    ) -> tuple[str, ...]:
        assert not (
            model_path is not None and path is not None
        ), "Need exactly one of path or model_path to be specified"

        if isinstance(model_path, str):
            new_path, base_path = model_path, dirname(model_path)
        elif isinstance(path, str):
            new_path, base_path = pj(path, f"model_epoch_{epoch}_step_{step}.safetensors"), path
        else:
            raise KeyError("Need either a path or model_path to be specified.")

        model_config = pj(base_path, "model_config.json")

        return new_path, model_config

    def save(self, path: str, epoch: int, step: int, save_bfloat: bool = True) -> str:
        makedirs(path, exist_ok=True)
        model_path, model_config = self.paths(path=path, epoch=epoch, step=step)

        if not exists(model_config):
            if hasattr(self.config, "init_dict"):
                write_file(self.config.init_dict, model_config)
            else:
                try:
                    write_file(self.config.__dict__, model_config)
                except Exception as e:
                    raise ValueError(f"Model config is required to be json serializable. Got exception {e}.")

        state_dict = {k.replace("_orig_mod.", ""): v for k, v in self.state_dict().items()}
        if save_bfloat:
            state_dict = store_as_dtype(state_dict)
        write_file(state_dict, model_path)

        return model_path

    @staticmethod
    def save_optimizer(path: str, optimizer: Optimizer, save_bfloat: bool = False) -> str:
        opt_path = pj(path, "optimizer_states.pt")
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in optimizer.state_dict().items()}
        if save_bfloat:
            state_dict = store_as_dtype(state_dict)
        write_file(state_dict, opt_path)

        return opt_path

    @classmethod
    def get_states_from_path(
        cls, model_path: str, device: t_device, dtype: torch.dtype, *, encoder_model: Optional[str] = None
    ):
        state = read_file(model_path, key_startswith=encoder_model, device=device)
        state = store_as_dtype(state, dtype=dtype)
        if encoder_model is not None:
            state = {k.replace(f"{encoder_model}.", ""): v for k, v in state.items()}
        return state

    @classmethod
    def get_config_from_path(cls, model_cfg_path: str, sub_key: Optional[str] = None):
        assert hasattr(cls, "config_type"), f"Class {cls.__name__} needs a config_type."
        data = read_file(model_cfg_path)
        if sub_key is not None:
            data = data[sub_key]
        return cls.config_type(**data)

    @classmethod
    def load(cls, model_path: str, encoder_model: Optional[str] = None, *, use_meta: bool = True, **kwargs) -> Module:
        dev = kwargs.pop("device") if "device" in kwargs else "cpu"
        dtype_str = kwargs.pop("dtype") if "dtype" in kwargs else "float32"

        device: t_device = t_device(dev) if isinstance(dev, str) else dev
        dtype = getattr(torch, dtype_str) if isinstance(dtype_str, str) else dtype_str

        # Loading to the correct device seems to create memory overhead.
        state = cls.get_states_from_path(model_path, device, dtype, encoder_model=encoder_model)
        cfg = cls.get_config_from_path(cls.paths(model_path=model_path)[1])

        if use_meta:
            with t_device("meta"):
                model: Module = cls(cfg, device=t_device("meta"), **kwargs)
        else:
            model = cls(cfg, **kwargs)

        model.load_state_dict(state, assign=True)
        return model.to(device)

    @classmethod
    def load_latest(
        cls, path_to_weights: str, steps_per_epoch: int = 40_000, gradient_accumulation: int = 1, **kwargs
    ) -> Module:
        if "/model_weights" not in path_to_weights:
            path_to_weights = pj(path_to_weights, "model_weights")

        from glob import glob

        def _get_epoch_step(filename: str) -> tuple[int, int]:
            def _while_numeric(string: str) -> int:
                final = ""
                for s in string:
                    if not s.isnumeric():
                        break
                    final += s
                return int(final)

            return (_while_numeric(filename.split("epoch_")[1])), _while_numeric(filename.split("step_")[1])

        files = glob(pj(path_to_weights, "*.safetensors"))
        latest_file = sorted(files, key=lambda x: _get_epoch_step(x))[-1]
        logger.info(f"Latest model_weights file is {latest_file}.")
        epoch, step = _get_epoch_step(latest_file)
        current_step = ((epoch - 1) * steps_per_epoch + step) * gradient_accumulation

        return cls.load(model_path=latest_file, current_epoch=epoch + 1, current_step=current_step, **kwargs)
