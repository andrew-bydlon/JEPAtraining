__author__ = ("Andrew Bydlon",)
__email__ = ("thelongdivider@proton.me",)

from dataclasses import dataclass
import logging
from math import ceil
from typing import Optional, Union, get_args

import torch
from torch import Tensor, device as t_device
from torch.nn import Module, Linear, functional as nn_fun
from torch.nn.modules.module import _addindent

from jepa_training.models.configs.transformer import VitEncoderConfig, VitDecoderConfig, ATTN_TYPES
from jepa_training.utils.torch_typing import FactoryKwargs, ModuleListRepr

from .flex_attention_blocks import mask_mod_generator
from .torchtune_fixes import (
    _MaskType,
    MultiHeadAttention,
    TransformerSelfAttentionLayer,
    FeedForward,
)
from .pos_embeddings import RoPE, Llama3ScaledRoPE, Llama4ScaledRoPE

logger = logging.getLogger(__name__)

__all__ = ["Roformer", "RoformerOutput"]

config_typing = Union[VitEncoderConfig, VitDecoderConfig]
NestedTensor = torch.nested._internal.nested_tensor.NestedTensor


class GradMultiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        res = x.new(x)
        return res

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


@dataclass
class RoformerOutput:
    encodings: Tensor
    intermediate_representations: list[Tensor]


class Roformer(Module):
    transformer_layer_cls = {TransformerSelfAttentionLayer}
    rope_module: Optional[RoPE | Llama3ScaledRoPE | Llama4ScaledRoPE]
    # Debugging -> set False
    log_block_mask_once: bool = True

    def __init__(self, cfg: config_typing, pad_seq_to: int = 0, **factory_kwargs: FactoryKwargs):
        super().__init__()

        self.config = cfg

        self.use_flex_attention = self._check_flex_attn_support()

        layer_list = []

        if self.config.rope_type == "RoPE":
            self.rope_module = RoPE(
                dim=self.config.head_dim,
                max_seq_len=self.config.full_sequence_length,
                base=self.config.rope_base,
                device=factory_kwargs["device"],
            )
        elif self.config.rope_type == "Llama3ScaledRoPE":
            self.rope_module = Llama3ScaledRoPE(
                dim=self.config.head_dim,
                max_seq_len=self.config.full_sequence_length,
                base=self.config.rope_base,
                old_context_len=2 * self.config.full_sequence_length,
                device=factory_kwargs["device"],
            )
        elif self.config.rope_type == "Llama4ScaledRoPE":
            self.rope_module = Llama4ScaledRoPE(
                dim=self.config.head_dim,
                max_seq_len=self.config.full_sequence_length,
                base=self.config.rope_base,
                old_context_len=2 * self.config.full_sequence_length,
                device=factory_kwargs["device"],
            )
        else:
            self.rope_module = None

        d = self.config.embedding_dim
        kv_d = self.config.kv_embedding_dim
        mlp_dim = self.config.ffn_dim

        if isinstance(self.config.use_up_proj, bool):
            use_up_proj = [self.config.use_up_proj] * self.config.num_layers
        else:
            assert isinstance(self.config.use_up_proj, int), f'config.use_up_proj must be bool or int. Got {type(self.config.use_up_proj)}'
            use_up_proj = [i % self.config.use_up_proj == 0 for i in range(1, self.config.num_layers + 1)]

        mlp_up_dim = [2 * mlp_dim if uup else mlp_dim for uup in use_up_proj]

        for layer_idx in range(self.config.num_layers):
            attn = MultiHeadAttention(
                embed_dim=self.config.embedding_dim,
                num_heads=self.config.num_attn_heads,
                num_kv_heads=self.config.kv_num_attn_heads,
                head_dim=self.config.head_dim,
                q_proj=Linear(d, d, bias=self.config.qkv_bias, **factory_kwargs),
                k_proj=Linear(d, kv_d, bias=self.config.qkv_bias, **factory_kwargs),
                v_proj=Linear(d, kv_d, bias=self.config.qkv_bias, **factory_kwargs),
                output_proj=Linear(d, d, bias=self.config.qkv_bias, **factory_kwargs),
                pos_embeddings=self.rope_module,
                max_seq_len=self.config.full_sequence_length,
                attn_dropout=self.config.attention_dropout,
                pad_seq_to=pad_seq_to,
            )

            mlp = FeedForward(
                up_proj=Linear(d, mlp_up_dim[layer_idx], bias=self.config.qkv_bias, **factory_kwargs),
                down_proj=Linear(mlp_dim, d, bias=self.config.qkv_bias, **factory_kwargs),
                doubled_mlp=use_up_proj[layer_idx],
                activation=self.config.activation_function,
            )

            layer = TransformerSelfAttentionLayer(
                attn=attn,
                mlp=mlp,
                sa_norm=self.config.get_normalization_module(**factory_kwargs),
                mlp_norm=self.config.get_normalization_module(**factory_kwargs),
                dropout=self.config.mlp_dropout,
            )

            layer_list.append(layer)

        self.layers = ModuleListRepr(layer_list)
        self.output_layer_norm = self.config.get_normalization_module(**factory_kwargs, output=True)

        # Reusable masks
        self.causal_mask: Optional[_MaskType] = None
        self.causal_window_mask: Optional[_MaskType] = None

        # Padding for compilation
        self.pad_seq_to = pad_seq_to

    def extra_repr(self) -> str:
        extras = []
        if "window" in self.config.attn_masking_set:
            extras.append(f"w = {self.config.attention_window_size}")
        if "block" in self.config.attn_masking_set:
            extras.append(f"b = {self.config.attention_block_size}")

        return "; ".join([f"Masking Type: {self.config.attn_masking_set}"] + extras)

    def __repr__(self):
        # We treat the extra repr like the sub-module, one item per line
        extra_lines = []
        extra_repr = self.extra_repr()
        # empty string will be split into list ['']
        if extra_repr:
            extra_lines = extra_repr.split("\n")
        child_lines = []
        for key, module in self._modules.items():
            mod_str = repr(module)
            mod_str = _addindent(mod_str, 2)
            child_lines.append("(" + key + "): " + mod_str)
        lines = extra_lines + child_lines

        main_str = self._get_name() + "("
        if lines:
            # simple one-liner info, which most builtin Modules will use
            if len(extra_lines) == 1 and not child_lines:
                main_str += extra_lines[0]
            else:
                main_str += "\n  " + "\n  ".join(lines) + "\n"

        main_str += ")"
        return main_str

    def _check_flex_attn_support(self) -> bool:
        if not self.config.use_flex_attention:
            return False

        if self.config.attention_dropout > 0:
            logger.info(
                "Flex attention does not support attention dropout. Use 0.0 to enable flex attention. "
                f"Got p = {self.config.attention_dropout}."
            )
            return False

        return True

    def apply_attention_config(self, attention_mask: Tensor) -> Tensor:
        attention_type = next(iter(self.config.attn_masking_set))
        window_size = self.config.attention_window_size

        if attention_type == "padding_mask":
            return attention_mask.unsqueeze(1)

        b, s = attention_mask.shape
        attention_mask = attention_mask.unsqueeze(1).repeat(1, s, 1)

        if attention_type == "causal_mask":
            return attention_mask.tril(diagonal=window_size)

        if attention_type == "window_mask":
            return attention_mask.tril(diagonal=window_size).triu(diagonal=-window_size)

        if attention_type == "causal_window_mask":
            return attention_mask.tril().triu(diagonal=-window_size)

        raise KeyError(f"self.config.attn_masking is {attention_type}. Expected {get_args(ATTN_TYPES)}.")

    @staticmethod
    def _convert_document_lengths_to_mask(document_lengths: NestedTensor):
        return torch.stack(
            [
                torch.block_diag(*[torch.full((u, u), fill_value=True, device=document_lengths.device) for u in b])
                for b in document_lengths
            ]
        )

    def create_block_mask(
        self,
        attention_mask: Optional[Tensor],
        document_lengths: Optional[NestedTensor],
        input_pos: Optional[Tensor],
        batch_size: int,
        seq_length: int,
        device: t_device,
    ) -> Optional[_MaskType]:
        # Use flash attention v2

        if self.config.use_flex_attention:
            # To avoid frequent flexattention recompiles, keep fixed small set of values of possible sequence lengths.
            if self.pad_seq_to:
                padded_seq_length = ceil(seq_length / self.pad_seq_to) * self.pad_seq_to
                if attention_mask is not None:
                    attention_mask = nn_fun.pad(attention_mask, (0, padded_seq_length - seq_length), value=False)
            else:
                padded_seq_length = seq_length

            block_mask = mask_mod_generator(
                batch_size=batch_size,
                seq_length=padded_seq_length,
                window_size=self.config.attention_window_size,
                block_size=self.config.attention_block_size,
                attention_mask=attention_mask,
                document_lengths=document_lengths,
                input_pos=input_pos,
                mask_mod_options=self.config.attn_masking_set,
            )

            if not self.log_block_mask_once and block_mask is not None:
                block_str = f"BlockMask(shape={block_mask.shape}, sparsity={block_mask.sparsity():.2f}%, \n"
                mask_str = block_mask.to_string(grid_size=-1, limit=batch_size).strip()
                block_str += mask_str
                block_str += "\n)"

                logger.info(f"Using flex attention block mask.\n{block_str}")
                self.log_block_mask_once = True

            return block_mask

        assert document_lengths is None, "Only flex attention supports document_lengths (e.g. sample packing)."

        if not self.config.attn_masking_set and document_lengths is None:
            if attention_mask is None or attention_mask.all():
                return None

        mask = (
            torch.ones(batch_size, seq_length, dtype=torch.bool, device=device)
            if attention_mask is None
            else attention_mask
        )
        return self.apply_attention_config(
            mask,
        )  # shape = (b, 1, s) or (b, s, s)

    def forward(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor] = None,
        *,
        document_lengths: Optional[NestedTensor] = None,
        input_pos: Optional[Tensor] = None,
        return_intermediates: bool = False,
    ) -> RoformerOutput:

        intermediate_results = []  # to store intermediate transformer outputs
        b, *_, s, d = inputs.shape

        block_mask = self.create_block_mask(attention_mask, document_lengths, input_pos, b, s, device=inputs.device)

        layer_inputs = inputs

        if self.rope_module is not None:
            self.rope_module.build_current_cache(s, input_pos=input_pos, assign=True)

        for layer in self.layers:
            if self.config.gradient_decay_ratio != 1.0:
                layer_inputs = GradMultiply.apply(layer_inputs, self.layer_wise_gradient_decay_ratio)

            layer_inputs = layer(layer_inputs, mask=block_mask)  # , input_pos=input_pos, flatten_pos=flatten_pos)

            if return_intermediates:
                intermediate_results.append(layer_inputs)

        if self.rope_module is not None:
            self.rope_module.clear_current_cache()

        outputs = self.output_layer_norm(layer_inputs)

        return RoformerOutput(encodings=outputs, intermediate_representations=intermediate_results)
