from dataclasses import dataclass
import logging
from math import sqrt
from typing import Optional, Self

import torch
from torch import Tensor
from torch.nn import Linear, Module, Conv1d, init as nn_init, Sequential, Parameter
from torch.nn.utils.parametrizations import weight_norm

from jepa_training.models.configs.transformer import VitEncoderConfig, VitDecoderConfig
from jepa_training.models.init_utils import transformer_initializer
from jepa_training.models.patch_embedding.modality_handler_v2 import (
    MaskingMetrics,
    MultimodalPatchEmbedding,
)
from jepa_training.utils.torch_typing import FactoryKwargs

from .transformer import Roformer, RoformerOutput


__all__ = ["VisionTransformerEncoder", "VisionDecoder", "VitOutputs", "VitDecoderOutputs"]

logger = logging.getLogger(__name__)
NestedTensor = torch.nested._internal.nested_tensor.NestedTensor


def _get_conv1d_relative_positional_module(
    emb_dim: int, kernel_size: int, group_size: int, activation: Module, **factory_kwargs
) -> Module:
    conv1d = Conv1d(
        emb_dim,
        emb_dim,
        kernel_size=kernel_size,
        padding=kernel_size // 2,
        groups=group_size,
        bias=False,
        **factory_kwargs,
    )
    nn_init.trunc_normal_(conv1d.weight, mean=0.0, std=0.02)

    wn_conv1d = weight_norm(conv1d)

    return Sequential(wn_conv1d, activation)


@dataclass
class VitOutputs:
    last_hidden_state: Tensor
    attention_mask: Optional[Tensor]
    pretrain_mask: Optional[Tensor]
    document_lengths: Optional[NestedTensor]
    intermediate_representations: list[Tensor]
    masking_metrics: MaskingMetrics


class VisionTransformerEncoder(Module):
    config_type = VitEncoderConfig

    transformer_layer_cls: set = {Roformer}
    transformer_layer_cls.update(Roformer.transformer_layer_cls)
    # Debugging -> set False
    log_doc_ids_once: bool = True

    def __init__(
        self, cfg: VitEncoderConfig, pretraining: bool = False, current_step: int = 0, **factory_kwargs: FactoryKwargs
    ):
        super().__init__()
        self.config = cfg

        self.pretraining = pretraining

        self.input_parser = MultimodalPatchEmbedding(
            self.config, pretraining=pretraining, current_step=current_step, **factory_kwargs
        )

        if self.config.use_pos_conv1d:
            self.positional_conv1d: Optional[Module] = _get_conv1d_relative_positional_module(
                self.config.embedding_dim,
                self.config.pos_conv1d_kernel,
                self.config.pos_conv1d_groups,
                self.config.activation_function,
            )
        else:
            self.positional_conv1d = None

        # self.encoder = Roformer(self.config, **factory_kwargs)  # For cases where dynamic compile can be used.
        self.encoder = Roformer(self.config, **factory_kwargs, pad_seq_to=128 if pretraining else 0)

        self.attention_mask_token = Parameter(torch.zeros(self.config.embedding_dim, **factory_kwargs))

        if next(self.parameters()).device.type != "meta":
            logger.info(f"Initializing {self.__class__.__name__} with transformer_initializer.")
            self.apply(transformer_initializer)
            nn_init.trunc_normal_(self.attention_mask_token, std=0.02)
            self.deep_norm()
        else:
            logger.info("Skipping transformer_initializer for meta device model.")

    def deep_norm(self):
        for idx, layer in enumerate(self.encoder.layers, 1):
            divisor = sqrt(2.0 * (idx))
            layer.attn.output_proj.weight.data.div_(divisor)
            layer.mlp.down_proj.weight.data.div_(divisor)

    def compile(self, **kwargs) -> Self:
        self.input_parser.compile(**kwargs)
        # Too many different shapes. Requires dynamic which currently yields NaN.
        # self.encoder = t_compile(self.encoder, **kwargs)
        if self.positional_conv1d is not None:
            self.positional_conv1d = torch.compile(self.positional_conv1d, **kwargs)  # type: ignore

        return self

    def extra_repr(self) -> str:
        return f"Pretraining: {self.pretraining}"

    def forward(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor],
        document_lengths: Optional[NestedTensor] = None,
        return_intermediates: bool = False,
    ) -> VitOutputs:
        patch_data = self.input_parser(inputs, attention_mask, document_lengths=document_lengths)
        patches, attention_mask, pretrain_mask, doc_lengths, sub_doc_lengths, masking_metrics = patch_data.encoder_tuple

        if not self.log_doc_ids_once and doc_lengths is not None:
            logger.info(f"Using document_lengths! First example: {document_lengths}")
            self.log_doc_ids_once = True

        b, s, d = patches.shape
        if attention_mask is not None:
            patches[attention_mask.logical_not()] = self.attention_mask_token.type_as(patches)

        if self.pretraining:
            assert isinstance(pretrain_mask, Tensor)

            if self.positional_conv1d is not None:
                patches[pretrain_mask] = 0
                convolved_patches = self.positional_conv1d(patches.transpose(1, 2))
                patches = patches + convolved_patches[..., :s].transpose(1, 2)

            unmasked = pretrain_mask.logical_not()
            sub_patches = patches[unmasked].reshape(b, -1, d)

            if attention_mask is not None:
                sub_attn_mask: Optional[Tensor] = attention_mask[unmasked].reshape(b, -1)
            else:
                sub_attn_mask = None

            encoder_output: RoformerOutput = self.encoder(
                sub_patches,
                sub_attn_mask,
                input_pos=unmasked,
                document_lengths=sub_doc_lengths,
                return_intermediates=return_intermediates,
            )

            patches = patches.type_as(encoder_output.encodings)
            patches[unmasked] = encoder_output.encodings.flatten(end_dim=1)

            return VitOutputs(
                last_hidden_state=patches,
                attention_mask=attention_mask,
                pretrain_mask=pretrain_mask,
                document_lengths=doc_lengths,
                intermediate_representations=encoder_output.intermediate_representations,
                masking_metrics=masking_metrics,
            )

        if self.positional_conv1d is not None:
            convolved_patches = self.positional_conv1d(patches.transpose(1, 2))
            patches = patches + convolved_patches[..., :s].transpose(1, 2)

        encoder_output = self.encoder(
            patches, attention_mask, document_lengths=doc_lengths, return_intermediates=return_intermediates
        )

        return VitOutputs(
            last_hidden_state=encoder_output.encodings,
            attention_mask=attention_mask,
            pretrain_mask=pretrain_mask,
            document_lengths=doc_lengths,
            intermediate_representations=encoder_output.intermediate_representations,
            masking_metrics=masking_metrics,
        )


@dataclass
class VitDecoderOutputs:
    last_hidden_state: Tensor
    attention_mask: Optional[Tensor]
    intermediate_representations: list[Tensor]


class VisionDecoder(Module):
    config_type = VitDecoderConfig

    transformer_layer_cls: set = {Roformer}
    transformer_layer_cls.update(Roformer.transformer_layer_cls)
    # Debugging -> set False
    log_doc_ids_once: bool = True

    def __init__(self, cfg: VitDecoderConfig, **factory_kwargs: FactoryKwargs):
        super().__init__()
        self.config = cfg

        self.input_projection = Linear(self.config.encoder_embedding_dim, self.config.embedding_dim, **factory_kwargs)
        self.decoder = Roformer(self.config, **factory_kwargs)
        self.output_projection = Linear(self.config.embedding_dim, self.config.encoder_embedding_dim, **factory_kwargs)
        self.output_normalization = self.config.get_normalization_module(
            self.config.encoder_embedding_dim, **factory_kwargs, output=True
        )

        if next(self.parameters()).device.type != "meta":
            self.apply(transformer_initializer)
            self.deep_norm()

    def deep_norm(self):
        for idx, layer in enumerate(self.decoder.layers, 1):
            divisor = sqrt(2.0 * (idx))
            layer.attn.output_proj.weight.data.div_(divisor)
            layer.mlp.down_proj.weight.data.div_(divisor)

    def forward(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor],
        document_lengths: Optional[NestedTensor] = None,
        return_intermediates: bool = False,
    ) -> VitDecoderOutputs:

        if not self.log_doc_ids_once and document_lengths is not None:
            logger.info(f"Using document_lengths! First example: {document_lengths}")
            self.log_doc_ids_once = True

        outputs: RoformerOutput = self.decoder(
            self.input_projection(inputs),
            attention_mask,
            document_lengths=document_lengths,
            return_intermediates=return_intermediates,
        )
        decodings = self.output_normalization(self.output_projection(outputs.encodings))

        return VitDecoderOutputs(
            last_hidden_state=decodings,
            attention_mask=attention_mask,
            intermediate_representations=outputs.intermediate_representations,
        )
