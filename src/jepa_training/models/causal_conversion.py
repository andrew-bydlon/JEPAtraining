from copy import deepcopy
import logging
from typing import Callable, Optional, Self, override, Iterator, Any

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, float32, bfloat16
from torch.nn import Parameter, Module

from jepa_training.utils.torch_typing import FactoryKwargs

from .base_model_class import BaseModel
from .configs.transformer import VitEncoderConfig
from .transformer_components.encoder_decoder import (
    VisionTransformerEncoder,
    VitOutputs,
)

__all__ = ["AttentionConverter"]

logger = logging.getLogger(__name__)
NestedTensor = torch.nested._internal.nested_tensor.NestedTensor


class AttentionConverter(BaseModel):
    config_type = VitEncoderConfig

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
        num_training_steps: int = 200_000,
        attention_additions: tuple[str, ...] = ("causal",),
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
            **kwargs,
        )

        org_config: VitEncoderConfig = deepcopy(self.config)
        self.config.attn_masking += attention_additions
        self.config.attn_masking = tuple(self.config.attn_masking_set)

        assert (
            self.config.attn_masking_set != org_config.attn_masking_set
        ), "No new attention method has been added. The models operate identically."

        self.causal_encoder = VisionTransformerEncoder(
            self.config, pretraining=False, current_step=current_step, **factory_kwargs
        )
        self.target_encoder = VisionTransformerEncoder(
            org_config, pretraining=False, current_step=current_step, **factory_kwargs
        )

    @override
    def train(self, mode: bool = True) -> Self:
        super().train(mode=mode)
        self.target_encoder.eval()

        return self

    @override
    @property
    def _trainable_named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        return self.causal_encoder.named_parameters()

    @override
    @property
    def _trainable_parameters(self) -> Iterator[Parameter]:
        return self.causal_encoder.parameters()

    @override
    def log_number_parameters(self) -> None:
        cp, cpt = self._parameter_count(self.causal_encoder)
        tp, tpt = self._parameter_count(self.target_encoder)
        logger.info(
            f"Model parameters:\n"
            f"\tCausal Encoder: {cp} of which {cpt} are trainable.\n"
            f"\tTarget Encoder: {tp} of which {tpt} are trainable.\n"
        )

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
    ) -> tuple[VitOutputs, VitOutputs] | tuple[Tensor, dict[str, Any]]:

        with torch.inference_mode():
            targets = self.target_encoder(
                inputs, attention_mask, document_lengths, return_intermediates=return_intermediates
            )

        causal_approx = self.causal_encoder(
            inputs, attention_mask, document_lengths, return_intermediates=return_intermediates
        )

        if return_loss:
            unaggregated_loss = self.loss_fn(causal_approx.last_hidden_state, targets.last_hidden_state.clone())
            return unaggregated_loss, {}

        return causal_approx, targets

    @override
    @classmethod
    def load(cls, model_path: str, encoder_model: Optional[str] = "context_encoder", **kwargs):
        dev = kwargs.pop("device") if "device" in kwargs else "cpu"
        dtype_str = kwargs.pop("dtype") if "dtype" in kwargs else "float32"

        device: torch.device = torch.device(dev) if isinstance(dev, str) else dev
        dtype: torch.dtype = getattr(torch, dtype_str) if isinstance(dtype_str, str) else dtype_str

        state = cls.get_states_from_path(model_path, device, dtype, encoder_model=encoder_model)
        cfg = cls.get_config_from_path(cls.paths(model_path=model_path)[1], sub_key="encoder_cfg")

        model: Module = cls(cfg, device=torch.device("meta"), dtype=dtype, **kwargs)

        assert isinstance(model.causal_encoder, Module)
        model.causal_encoder.load_state_dict(state, assign=True)
        assert isinstance(model.target_encoder, Module)
        model.target_encoder.load_state_dict({k: v.clone() for k, v in state.items()}, assign=True)

        return model.to(device, non_blocking=True)
