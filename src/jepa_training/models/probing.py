from dataclasses import dataclass, field
from functools import cached_property
import logging
from os import makedirs
from os.path import join as pj
from typing import Callable, Optional, Self, override, Sequence

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, float32, bfloat16
from torch.nn import Module, CrossEntropyLoss, BCEWithLogitsLoss
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from torch_data_loading.utils.data_loading_output_class import DataLoadingOutput
from torch_data_loading.utils.io_utils import read_file, write_file

from jepa_training.optimization.metrics import MultiClassClassificationMetrics, MultiLabelClassificationMetrics
from jepa_training.optimization.simple_loss_aggregator import LossAggregator
from jepa_training.utils.torch_typing import FactoryKwargs

from .base_model_class import BaseModel, ScalerTypes
from .configs.transformer import VitEncoderConfig
from .transformer_components.encoder_decoder import (
    VisionTransformerEncoder,
)
from . import probing_models


__all__ = ["ProbingTrainer"]

logger = logging.getLogger(__name__)
NestedTensor = torch.nested._internal.nested_tensor.NestedTensor


@dataclass
class Probe:
    probe_name: str
    probe: Module
    lr: float
    optimizer: Optimizer
    grad_scaler: ScalerTypes
    metric_class: MultiClassClassificationMetrics | MultiLabelClassificationMetrics
    loss_aggregator: LossAggregator
    dev_stats: dict[int, dict[str, float]] = field(default_factory=lambda: dict())
    best_dev_stats: dict[str, float] = field(default_factory=lambda: dict())
    best_weights: dict[str, Tensor] = field(default_factory=lambda: dict())
    early_stopping_count: int = 0
    enabled: bool = True

    def to(self, device: t_device, dtype: t_dtype, non_blocking: bool = True, **kwargs):
        self.probe.to(device=device, dtype=dtype, non_blocking=non_blocking, **kwargs)
        self.metric_class.to(device=device, dtype=dtype, non_blocking=non_blocking, **kwargs)
        self.loss_aggregator.to(device=device, dtype=dtype, non_blocking=non_blocking, **kwargs)
        return self

    def train(self, mode: bool = True):
        self.probe.train(mode=mode)
        self.metric_class.train(mode=mode)
        self.loss_aggregator.train(mode=mode)
        return self

    @cached_property
    def full_name(self) -> str:
        return f"{self.probe_name}_LR_{self.lr}"

    def reset(self):
        self.loss_aggregator.reset()
        self.metric_class.reset()

    def compute_tuple(self) -> tuple[float, dict[str, float]]:
        return self.loss_aggregator.compute().item(), self.metric_class.compute()

    def compute(self) -> dict[str, float]:
        loss, metrics = self.compute_tuple()
        return dict(loss=loss, **metrics)


class ProbingTrainer(BaseModel):
    config_type = VitEncoderConfig
    mt_map = dict(
        LinearLastLayer="Lin_Probe",
        LinearAllLayer="Lin_Full",
        TransformerAllLayer="Trans_Full",
        TransformerLayerAggregator="Trans_Attn",
    )

    metric_keys: tuple[str]

    def __init__(
        self,
        cfg: VitEncoderConfig,
        loss_fn: Optional[Callable] = None,
        autocast_dtype: torch.dtype = bfloat16,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = float32,
        minimal_scaling_factor: int = 1,
        current_epoch: int = 1,
        current_step: int = 0,
        num_training_steps: int = 5_000,
        model_types: tuple[tuple[str, tuple[float, ...]], ...] = (
            ("LinearLastLayer", (1e-4, 5e-5, 2.5e-5)),
            ("LinearAllLayer", (1e-4, 5e-5, 2.5e-5)),
            ("TransformerAllLayer", (5e-5, 2.5e-5, 1e-5)),
            ("TransformerLayerAggregator", (5e-5, 2.5e-5, 1e-5)),
        ),
        dataset_name: str = "",
        num_classes: int = 527,
        top_k: int = 3,
        early_stopping_threshold: int = 3,
        **kwargs,
    ):
        factory_kwargs = FactoryKwargs(device=device, dtype=dtype)

        self.classification_style = "multilabel"
        if loss_fn is None:
            if dataset_name in ("GTZAN", "CochlScene", "VocalSounds", "MELD"):
                loss_fn = CrossEntropyLoss(reduction="none")  # , label_smoothing=0.01)
                self.classification_style = "multiclass"
            else:
                loss_fn = BCEWithLogitsLoss(reduction="none")

        super().__init__(
            cfg,
            loss_fn=loss_fn,
            autocast_dtype=autocast_dtype,
            **factory_kwargs,
            minimal_scaling_factor=minimal_scaling_factor,
            current_ecoch=current_epoch,
            current_step=current_step,
            num_training_steps=num_training_steps,
            **kwargs,
        )

        self.encoder = VisionTransformerEncoder(self.config, **factory_kwargs)

        self.model_types = model_types
        self.num_classes = num_classes
        self.top_k = top_k

        self.early_stopping_threshold = early_stopping_threshold

        self.probes = self.get_probes(**factory_kwargs)
        self.metric_keys = self.probes[0].metric_class.metric_keys

        # Register all probing models for use with to() and train()/eval()
        for idx, p in enumerate(self.probes):
            base_name = f"Probe {idx}: " + p.full_name.replace(".", "_")
            self.add_module(base_name, p.probe)
            self.add_module(base_name + "_Metric", p.metric_class)
            self.add_module(base_name + "_LossAgg", p.loss_aggregator)

    @property
    def enabled_probes(self) -> list[Probe]:
        return [p for p in self.probes if p.enabled]

    @override
    def reset_metrics(self) -> None:
        self.data_time_queue.clear()
        self.model_time_queue.clear()

        [p.reset() for p in self.probes]

    def get_metric(self, device: t_device = t_device("cpu")):
        return (
            MultiLabelClassificationMetrics(num_classes=self.num_classes).to(device, non_blocking=True)
            if self.classification_style == "multilabel"
            else MultiClassClassificationMetrics(num_classes=self.num_classes, top_k=self.top_k).to(
                device, non_blocking=True
            )
        )

    def get_probes(self, **factory_kwargs: FactoryKwargs) -> list[Probe]:

        probes: list[Probe] = []
        for mt, learning_rates in self.model_types:
            for lr in learning_rates:
                probe = getattr(probing_models, mt)(
                    input_dimension=self.config.embedding_dim,
                    num_classes=self.num_classes,
                    num_layers=self.config.num_layers,
                    **factory_kwargs,
                )

                probe_name = self.mt_map[mt]

                probes.append(
                    Probe(
                        probe_name=probe_name,
                        probe=probe,
                        lr=lr,
                        optimizer=self.get_optimizer_probes(probe, lr=lr),
                        grad_scaler=self.get_grad_scaler(),
                        metric_class=self.get_metric(device=factory_kwargs["device"]),
                        loss_aggregator=LossAggregator(**factory_kwargs),
                    )
                )

        return probes

    @override
    def train(self, mode: bool = True) -> Self:
        super().train(mode=mode)
        self.encoder.eval()
        return self

    @staticmethod
    def _get_decay_parameters_probes(probe: Module, types: Sequence[str] = ("_norm", ".bias")):
        nd_parameter_names, nd_parameters = [], []
        d_parameter_names, d_parameters = [], []
        for n, m in probe.named_parameters():
            if any(mt in n for mt in types):
                nd_parameter_names.append(n)
                nd_parameters.append(m)
            else:
                d_parameter_names.append(n)
                d_parameters.append(m)
        return nd_parameter_names, nd_parameters, d_parameter_names, d_parameters

    def get_optimizer_probes(self, probe: Module, **kwargs) -> Optimizer:
        nd_names, no_decay, d_names, decay = self._get_decay_parameters_probes(probe)

        logging.debug(f"No decay parameters: {nd_names}")
        logging.debug(f"Decay parameters: {d_names}")

        weight_decay = kwargs.pop("weight_decay") if "weight_decay" in kwargs else 0.01

        params = [
            {
                "params": decay,
                "weight_decay": weight_decay,
            },
            {
                "params": no_decay,
                "weight_decay": 0.0,
            },
        ]
        return torch.optim.AdamW(params=params, **kwargs)

    def compile_fn(self, **kwargs) -> Self:
        self.encoder = torch.compile(self.encoder, **kwargs)  # type: ignore
        for p in self.probes:
            p.probe = torch.compile(p.probe, **kwargs)  # type: ignore

        return self

    @override
    def forward(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor] = None,
        document_lengths: Optional[NestedTensor] = None,
        labels: Optional[Tensor] = None,  # Optional for typing.
        *,
        return_loss: bool = True,
        return_intermediates: bool = True,
        **_kwargs,
    ):
        with torch.no_grad():
            encoder_outputs = self.encoder(inputs, attention_mask, return_intermediates=return_intermediates)
            stack = torch.stack(encoder_outputs.intermediate_representations)

        assert labels is not None, "Configure datapipes to yield label tensors for probing task."

        losses = []
        for p in self.enabled_probes:
            p_out = p.probe(stack, encoder_outputs.attention_mask)
            losses.append(self.loss_fn(p_out, labels))
            p.metric_class.update(p_out, labels)

        return losses, {}

    def _get_loss(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor] = None,
        document_lengths: Optional[NestedTensor] = None,
        *args,
        **kwargs,
    ) -> tuple[Tensor, dict[str, float]]:
        with self.autocast:
            unaggregated_losses, metrics_dict = self(inputs, attention_mask, document_lengths, *args, **kwargs)
            losses = []
            for p, loss in zip(self.enabled_probes, unaggregated_losses):
                losses.append(p.loss_aggregator(loss))

        return losses, metrics_dict  # type: ignore

    @override
    def _apply_scaler_and_optimize(
        self,
        loss: Tensor,
        optimizers: Optimizer,
        scheduler: LRScheduler,
        gradient_clipping: Optional[float] = None,
    ) -> None:
        for ls, p in zip(loss, self.enabled_probes):
            if p.grad_scaler is not None:
                p.grad_scaler.scale(ls).backward()

                if gradient_clipping:
                    p.grad_scaler.unscale_(p.optimizer)

                p.grad_scaler.step(p.optimizer)
                p.grad_scaler.update()
                if p.grad_scaler._scale is not None:
                    p.grad_scaler._scale = torch.clamp(p.grad_scaler._scale, min=self.minimal_scaling_factor)

            else:
                ls.backward()
                p.optimizer.step()

            p.optimizer.zero_grad()

    @override
    def data_handler(self, data: DataLoadingOutput):
        return (
            data.input_features,
            data.attention_mask,
            data.document_lengths,
            data.labels.to(data.input_features.device, non_blocking=True),
        )  # type: ignore

    @override
    def metrics_handler(self, metrics: dict[str, float]):
        pass

    @override
    def end_of_train_epoch(self):
        self.reset_metrics()

    @override
    def record_dev_metrics(self) -> None:
        for p in self.enabled_probes:
            p.dev_stats[self.epoch] = p.compute()
            loss = p.dev_stats[self.epoch]["loss"]

            current_best = p.best_dev_stats.get("loss", torch.inf)

            if loss < current_best - self.loss_improvement_success_criterion:
                p.best_dev_stats = p.dev_stats[self.epoch]
                p.best_dev_stats["epoch"] = self.epoch
                logging.info(f"{p.full_name} at epoch {self.epoch} improved from {current_best:.5g} to {loss:.5g}.")
                p.early_stopping_count = 0
                p.best_weights = {k: v.detach().cpu() for k, v in p.probe.state_dict().items()}

            else:
                p.early_stopping_count += 1
                logging.info(
                    f"{p.probe_name} at epoch {self.epoch} did NOT improve ({p.early_stopping_count} / "
                    f"{self.early_stopping_threshold}). Best loss is {current_best:.5g} vs. current loss {loss:.5g}."
                )

    def early_stopping_logic(self):
        for p in self.enabled_probes:
            if p.early_stopping_count >= self.early_stopping_threshold:
                p.enabled = False

                mets_string = ",  ".join(f"{k}: {v:.5g}" for k, v in p.best_dev_stats.items())
                logger.info(
                    f"Model {p.probe_name} stopped after {self.early_stopping_threshold} epochs without loss "
                    f"improvement. The best metrics achieved (based only on loss) were \n{mets_string}"
                )

    @override
    def end_of_dev_epoch(self) -> None:
        self.record_dev_metrics()
        self.early_stopping_logic()
        self.reset_metrics()

    def start_of_test_epoch(self) -> None:
        super().start_of_test_epoch()

        for p in self.probes:
            p.probe.load_state_dict(p.best_weights)
            p.enabled = True

    def end_of_test_epoch(self) -> None:
        assert hasattr(self, "save_path"), "Need to assign save_path prior to running test_epoch()."

        metrics = {p.full_name: p.compute() for p in self.probes}
        metrics["best"] = dict(
            loss=min(v["loss"] for v in metrics.values()),
            epoch=-1,
            **{k: max(v[k] for v in metrics.values()) for k in self.metric_keys},
        )

        test_metrics_path = pj(self.save_path, "model_weights", "best_test_probe_metrics.json")
        logger.info(f"Writing test metrics to {test_metrics_path}")
        write_file(metrics, test_metrics_path, indent=4)

        self.reset_metrics()

    def early_stop_loop(self) -> bool:
        return not self.enabled_probes

    def end_of_loop(self):
        logger.info("Best metrics:")

        for p in self.probes:
            for k in self.metric_keys:
                p.best_dev_stats[k] = max(u[k] for u in p.dev_stats.values())

        metrics = [[p.full_name, *p.best_dev_stats.values()] for p in self.probes]

        curr_log_length = self.log_length
        self.log_length = 23

        log_header = ["Model Name with LR"] + list(p.best_dev_stats)

        strings = [s + " " * (self.log_length - len(s)) for s in log_header]
        logger.info("|| " + " || ".join(strings) + " ||")

        # Lowest loss
        metrics = sorted(metrics, key=lambda x: x[1])
        for m in metrics:
            logger.info(self.pad_log_list(m))

        # Save Weights
        makedirs(pj(self.save_path, "model_weights"), exist_ok=True)
        model_path = pj(self.save_path, "model_weights", "best_probe_weights.pt")
        logger.info(f"Saving models to {model_path}")
        write_file({p.full_name: p.best_weights for p in self.probes}, model_path)

        # Save Metrics
        metrics_path = pj(self.save_path, "model_weights", "best_dev_probe_metrics.json")
        logger.info(f"Saving dev metrics to {metrics_path}")
        dev_stats = {p.full_name: p.best_dev_stats for p in self.probes}
        dev_stats["best"] = dict(
            loss=min(v["loss"] for v in dev_stats.values()),
            epoch="N/A",
            **{k: max(v[k] for v in dev_stats.values()) for k in self.metric_keys},
        )
        write_file(dev_stats, metrics_path, indent=4)

        self.log_length = curr_log_length

    @cached_property
    def log_list(self) -> list[str]:
        return ["Model Name", "LR", "Epoch", "Step", "Loss", *self.metric_keys, "Data Time", "Model Time"]

    @cached_property
    def empty_log(self) -> str:
        empty_entry = "*" * self.log_length
        return self.pad_log_list([empty_entry] * len(self.log_list))

    def log(
        self,
        epoch: int,
        step: int,
        scheduler: Optional[LRScheduler],
        steps_per_epoch: int,
        tensorboard_logger: Optional[SummaryWriter] = None,
    ) -> None:
        enabled_probes = self.enabled_probes
        pad_ln = len(enabled_probes) - 1

        epoch_strings = [str(epoch)] + [""] * pad_ln
        step_strings = [str(step)] + [""] * pad_ln

        data_times = [self.data_time_queue.mean()] + [""] * pad_ln
        model_times = [self.model_time_queue.mean()] + [""] * pad_ln

        current_model_name: Optional[str] = None
        logger.info(self.empty_log)

        for p, ep, stp, dt, mt in zip(self.enabled_probes, epoch_strings, step_strings, data_times, model_times):
            if current_model_name != p.probe_name:
                current_model_name = p.probe_name
                model_name = p.probe_name
            else:
                model_name = ""

            loss, metric = p.compute_tuple()
            logger.info(self.pad_log_list([model_name, p.lr, ep, stp, loss, *list(metric.values()), dt, mt]))

    @override
    @classmethod
    def get_states_from_path(
        cls,
        model_path: str,
        device: torch.device,
        dtype: torch.dtype,
        *,
        encoder_model: Optional[str] = "context_encoder",
    ):
        return super().get_states_from_path(model_path, device, dtype, encoder_model=encoder_model)

    @override
    @classmethod
    def get_config_from_path(cls, model_cfg_path: str, sub_key: Optional[str] = None):
        config = read_file(model_cfg_path)
        config = config.get("encoder_cfg", config)
        return cls.config_type(**config)

    @override
    @classmethod
    def load(cls, model_path: str, encoder_model: Optional[str] = "context_encoder", **kwargs) -> Self:
        dev = kwargs.pop("device") if "device" in kwargs else "cpu"
        dtype_str = kwargs.pop("dtype") if "dtype" in kwargs else "float32"

        device: torch.device = torch.device(dev) if isinstance(dev, str) else dev
        dtype: torch.dtype = getattr(torch, dtype_str) if isinstance(dtype_str, str) else dtype_str

        state = cls.get_states_from_path(model_path, device, dtype, encoder_model=encoder_model)
        cfg = cls.get_config_from_path(cls.paths(model_path=model_path)[1])

        model: Self = cls(cfg, device=device, dtype=dtype, **kwargs)

        assert isinstance(model.encoder, Module)
        model.encoder.load_state_dict(state, assign=True)

        return model.to(device, non_blocking=True)

    @override
    def save(self, path: str, epoch: int, step: int, save_bfloat: bool = True) -> str:
        return "Not saving probes for now."

    @override
    @staticmethod
    def save_optimizer(path: str, optimizer: Optimizer, save_bfloat: bool = True) -> str:
        return "Not saving optimizer probes for now."
