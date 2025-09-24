from functools import cached_property
from itertools import chain
import logging
from typing import Callable, Optional, Self, override, Iterator

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, float32, bfloat16
from torch.nn import Parameter, init as nn_init
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from jepa_training.utils.torch_typing import FactoryKwargs

from .base_model_class import BaseModel
from .configs.jepa import JepaConfig
from .transformer_components.encoder_decoder import (
    VisionTransformerEncoder,
    VisionDecoder,
    VitOutputs,
    VitDecoderOutputs,
)
from .patch_embedding.modality_handler import MaskingMetrics

__all__ = ["JepaTrainer"]

logger = logging.getLogger(__name__)
NestedTensor = torch.nested._internal.nested_tensor.NestedTensor


class JepaTrainer(BaseModel):
    config_type = JepaConfig

    def __init__(
        self,
        cfg: JepaConfig,
        loss_fn: Optional[Callable] = None,
        autocast_dtype: torch.dtype = bfloat16,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = float32,
        minimal_scaling_factor: int = 1,
        current_epoch: int = 1,
        current_step: int = 0,
        num_training_steps: int = 200_000,
        ema_scales: tuple[float, float] = (0.996, 1.0),
        ema_logging_updates: int = 10,  # 1 extra @ 0
        **kwargs,
    ):
        factory_kwargs = FactoryKwargs(device=device, dtype=dtype)
        super().__init__(
            cfg,
            loss_fn=loss_fn,
            autocast_dtype=autocast_dtype,
            **factory_kwargs,
            minimal_scaling_factor=minimal_scaling_factor,
            current_epoch=current_epoch,
            current_step=current_step,
            num_training_steps=num_training_steps,
            metric_names=("mask_ratio", "struct_mask"),
            **kwargs,
        )

        self.context_encoder = VisionTransformerEncoder(
            self.config.encoder_cfg, pretraining=True, current_step=current_step, **factory_kwargs
        )
        self.pretrain_mask_token = Parameter(
            nn_init.trunc_normal_(torch.zeros(self.config.encoder_cfg.embedding_dim, **factory_kwargs), std=0.02)
        )
        self.predictor = VisionDecoder(self.config.decoder_cfg, **factory_kwargs)

        self.target_encoder = VisionTransformerEncoder(self.config.encoder_cfg, device=t_device("meta"), dtype=dtype)

        self._copy_weights()

        self.ema_start, self.ema_end = ema_scales
        self.log_count = ema_logging_updates

    def train(self, mode: bool = True) -> Self:
        super().train(mode=mode)
        self.target_encoder.eval()

        return self

    @torch.no_grad()
    def _copy_weights(self) -> None:
        state_dict = {k: v.clone() for k, v in self.context_encoder.state_dict().items()}
        self.target_encoder.load_state_dict(state_dict, assign=True)

        for x in self.target_encoder.parameters():
            x.requires_grad = False

    @override
    @property
    def _trainable_named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        return chain(
            self.context_encoder.named_parameters(),
            self.predictor.named_parameters(),
            [("pretrain_mask_token", self.pretrain_mask_token)],
        )

    @override
    @property
    def _trainable_parameters(self) -> Iterator[Parameter]:
        return chain(self.context_encoder.parameters(), self.predictor.parameters(), [self.pretrain_mask_token])

    @cached_property
    def ema_tracking(self) -> dict[int, str]:
        indices = [int(i * ((self.num_training_steps - 1) / self.log_count)) for i in range(self.log_count + 1)]
        return {i: f"{int(j * 100 / self.log_count)}%" for j, i in enumerate(indices)}

    @property
    def _ema_multiple(self) -> float:
        m = self.ema_start + (self.ema_end - self.ema_start) * self.current_step / self.num_training_steps
        return min(m, 1.0)

    @torch.no_grad()
    def _update_ema(self, m: float) -> None:
        for param_q, param_k in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(m).add_((1.0 - m) * param_q.detach().data)

    @torch.no_grad()
    def _apply_ema(self) -> None:
        m = self._ema_multiple

        if self.current_step in self.ema_tracking:
            logger.info(f"EMA updates are {self.ema_tracking[self.current_step]} complete. Scaler is {m}.")

        self.current_step += 1

        if isinstance(self, FSDP):
            with FSDP.summon_full_params(self.context_encoder), FSDP.summon_full_params(self.target_encoder):
                self._update_ema(m)

        else:
            self._update_ema(m)

    def compile_fn(self, **kwargs) -> Self:
        self.context_encoder.compile(**kwargs)
        self.target_encoder = torch.compile(self.target_encoder, **kwargs)  # type: ignore
        self.predictor = torch.compile(self.predictor, **kwargs)  # type: ignore

        return self

    @override
    def log_number_parameters(self) -> None:
        cp, cpt = self._parameter_count(self.context_encoder)
        pp, ppt = self._parameter_count(self.predictor)
        tp, tpt = self._parameter_count(self.target_encoder)
        logger.info(
            f"Model parameters:\n"
            f"\tContext Encoder: {cp} of which {cpt} are trainable.\n"
            f"\tPredictor: {pp} of which {ppt} are trainable.\n"
            f"\tTarget Encoder: {tp} of which {tpt} are trainable.\n"
        )

    def log(
        self,
        epoch: int,
        step: int,
        scheduler: Optional[LRScheduler],
        steps_per_epoch: int,
        tensorboard_logger: Optional[SummaryWriter],
    ) -> None:
        super().log(epoch, step, scheduler, steps_per_epoch, tensorboard_logger)
        if self.training and tensorboard_logger is not None:
            tensorboard_logger.add_scalar("Train/EMA Scale", self._ema_multiple, (epoch - 1) * steps_per_epoch + step)

    @override
    def forward(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor] = None,
        document_lengths: Optional[NestedTensor] = None,
        *,
        return_loss: bool = True,
        return_intermediates: bool = False,
        **_kwargs,
    ) -> tuple[VitOutputs, VitDecoderOutputs, VitOutputs] | tuple[Tensor, MaskingMetrics]:

        with torch.inference_mode():
            targets = self.target_encoder(
                inputs, attention_mask, document_lengths, return_intermediates=return_intermediates
            )

        context = self.context_encoder(
            inputs, attention_mask, document_lengths, return_intermediates=return_intermediates
        )
        context.last_hidden_state[context.pretrain_mask] = self.pretrain_mask_token.type_as(context.last_hidden_state)
        predictions = self.predictor(context.last_hidden_state, context.attention_mask, context.document_lengths)

        if return_loss:
            unaggregated_loss = self.loss_fn(predictions.last_hidden_state, targets.last_hidden_state.clone())[
                context.attention_mask * context.pretrain_mask
            ]

            return unaggregated_loss, context.masking_metrics

        return context, predictions, targets

    @override
    def train_step(
        self,
        *args,
        optimizer: Optimizer,
        lr_scheduler: LRScheduler,
        update_gradients: bool = True,
        gradient_clipping: Optional[float] = None,
        **kwargs,
    ) -> tuple[Tensor, dict[str, float]]:

        loss, metrics = super().train_step(
            *args,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            update_gradients=update_gradients,
            gradient_clipping=gradient_clipping,
            **kwargs,
        )

        if update_gradients:
            self._apply_ema()

        return loss, metrics

    @override
    def metrics_handler(self, metrics: dict[str, float]):
        self.metrics["mask_ratio"].append(metrics["mask_ratio"])
        self.metrics["struct_mask"].append(metrics["struct_mask_rate"])
