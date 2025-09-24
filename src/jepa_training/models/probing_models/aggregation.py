from typing import Optional

import torch
from torch.nn import Module, Parameter, Linear
from torch import Tensor

from jepa_training.models.transformer_components.torchtune_fixes import MultiHeadAttention
from jepa_training.utils.torch_typing import FactoryKwargs

__all__ = ["mean_of_inputs", "LinearLayerAggregator", "AttentionLayerAggregator"]


def mean_of_inputs(inputs: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
    if attention_mask is None:
        return inputs.mean(dim=1)
    else:
        am = attention_mask.unsqueeze(-1)
        inputs *= am.type_as(inputs)
        seq_len = am.sum(dim=1)
        return inputs.sum(dim=1) / seq_len


class LinearLayerAggregator(Module):
    def __init__(self, num_layers: int = 2, **factory_kwargs: FactoryKwargs):
        super().__init__()
        self.aggregator = Parameter(torch.full((num_layers,), fill_value=1 / num_layers, **factory_kwargs))

    def forward(self, inputs: Tensor) -> Tensor:
        # (num_layers, B, S, d) -> (B, S, d)
        return inputs.movedim(0, -1) @ (self.aggregator / torch.norm(self.aggregator, p=1))


class AttentionLayerAggregator(Module):
    def __init__(
        self, input_dimension: int, hidden_dim: int, allow_compile_break: bool = False, **factory_kwargs: FactoryKwargs
    ):
        super().__init__()
        self.input_parser = MultiHeadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            num_kv_heads=4,
            head_dim=hidden_dim // 4,
            q_proj=Linear(input_dimension, hidden_dim, bias=False, **factory_kwargs),
            k_proj=Linear(input_dimension, hidden_dim, bias=False, **factory_kwargs),
            v_proj=Linear(input_dimension, hidden_dim, bias=False, **factory_kwargs),
            output_proj=Linear(hidden_dim, hidden_dim, bias=False, **factory_kwargs),
        )
        self.hidden_dim = hidden_dim
        self.allow_compile_break = allow_compile_break

    def forward(self, inputs: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        nl, b, s, d = inputs.shape
        # Treat number of layers as the sequence dimension.
        reshaped_inputs = inputs.movedim(0, -2)

        if self.allow_compile_break and attention_mask is not None:
            # Technique to minimize compute by (<= b * s, nl, d). Breaks compile
            reshaped_inputs = reshaped_inputs[attention_mask]

            # (<= b * s, hidden_dim)
            parsed_inputs = self.input_parser(reshaped_inputs, reshaped_inputs).mean(dim=1)
            transformer_inputs = torch.zeros(
                b, s, self.hidden_dim, device=parsed_inputs.device, dtype=parsed_inputs.dtype
            )
            transformer_inputs[attention_mask] = parsed_inputs
            return transformer_inputs

        # (b * s, nl, d)
        reshaped_inputs = reshaped_inputs.flatten(end_dim=1).contiguous()
        # (b * s, hidden_dim)
        parsed_inputs = self.input_parser(reshaped_inputs, reshaped_inputs).mean(dim=1)

        return parsed_inputs.reshape(b, s, self.hidden_dim)
