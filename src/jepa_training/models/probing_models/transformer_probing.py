from typing import Optional

from torch import Tensor
from torch.nn import Module, Linear

from jepa_training.models.configs.transformer import VitDecoderConfig
from jepa_training.models.transformer_components.transformer import Roformer
from jepa_training.utils.torch_typing import FactoryKwargs

from .aggregation import LinearLayerAggregator, AttentionLayerAggregator, mean_of_inputs

__all__ = ["TransformerAllLayer", "TransformerLayerAggregator"]


class TransformerAllLayer(Module):
    def __init__(
        self,
        input_dimension: int,
        num_classes: int,
        num_layers: int,
        dropout: float = 0.1,
        *,
        hidden_dim: int = 512,
        num_transformer_layers: int = 2,
        **factory_kwargs: FactoryKwargs
    ):
        super().__init__()
        self.input_parser = LinearLayerAggregator(num_layers, **factory_kwargs)
        self.downsampler = Linear(input_dimension, hidden_dim, **factory_kwargs)

        self.config = VitDecoderConfig(
            embedding_dim=hidden_dim,
            num_layers=num_transformer_layers,
            gqa_factor=1,
            rope_type="None",
            use_up_proj=False,
            num_attn_heads=4,
            mlp_dropout=dropout,
        )

        self.backbone = Roformer(self.config, **factory_kwargs)
        self.predictor = Linear(hidden_dim, num_classes, **factory_kwargs)

    def forward(self, inputs: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        parsed_inputs = self.input_parser(inputs)
        parsed_inputs = self.downsampler(parsed_inputs)
        transformer_outputs = self.backbone(parsed_inputs, attention_mask).encodings
        return self.predictor(mean_of_inputs(transformer_outputs, attention_mask))


class TransformerLayerAggregator(Module):
    def __init__(
        self,
        input_dimension: int,
        num_classes: int,
        num_layers: int,
        dropout: float = 0.1,
        *,
        hidden_dim: int = 512,
        num_transformer_layers: int = 2,
        **factory_kwargs: FactoryKwargs
    ):
        super().__init__()

        self.input_parser = AttentionLayerAggregator(input_dimension, hidden_dim, **factory_kwargs)

        self.config = VitDecoderConfig(
            embedding_dim=hidden_dim,
            num_layers=num_transformer_layers,
            gqa_factor=1,
            rope_type="None",
            use_up_proj=False,
            num_attn_heads=4,
            mlp_dropout=dropout,
        )

        self.backbone = Roformer(self.config, **factory_kwargs)
        self.predictor = Linear(hidden_dim, num_classes, **factory_kwargs)

    def forward(self, inputs: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        parsed_inputs = self.input_parser(inputs, attention_mask)
        transformer_outputs = self.backbone(parsed_inputs, attention_mask).encodings

        return self.predictor(mean_of_inputs(transformer_outputs, attention_mask))
