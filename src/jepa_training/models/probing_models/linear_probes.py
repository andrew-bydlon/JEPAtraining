from typing import Optional

from torch.nn import Module, Linear, ReLU, Sequential, Dropout
from torch import Tensor

from jepa_training.utils.torch_typing import FactoryKwargs

from .aggregation import LinearLayerAggregator, mean_of_inputs

__all__ = ["LinearLastLayer", "LinearAllLayer"]


class LastLayerParser(Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return inputs[-1]


class LinearLastLayer(Module):
    def __init__(
        self,
        input_dimension: int,
        num_classes: int,
        num_layers: int = 0,  # placeholder
        dropout: float = 0.1,
        *,
        hidden_dim: int = 512,
        num_mlp_layers: int = 2,
        **factory_kwargs: FactoryKwargs
    ):
        super().__init__()

        self.input_parser: Module = LastLayerParser()

        if num_mlp_layers == 1:
            self.mlp = Sequential()
            self.predictor = Linear(input_dimension, num_classes, **factory_kwargs)
        else:
            layers = [Linear(input_dimension, hidden_dim, **factory_kwargs), ReLU(), Dropout(p=dropout)]
            for _ in range(1, num_mlp_layers - 1):
                layers.extend([Linear(hidden_dim, hidden_dim, **factory_kwargs), ReLU(), Dropout(p=dropout)])

            self.mlp = Sequential(*layers)
            self.predictor = Linear(hidden_dim, num_classes, **factory_kwargs)

    def forward(self, inputs: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        # (num_layers, B, S, d) -> (B, S, hidden_dim)
        inputs = self.mlp(self.input_parser(inputs))
        aggregated_outputs = mean_of_inputs(inputs)
        return self.predictor(aggregated_outputs)


class LinearAllLayer(LinearLastLayer):
    def __init__(
        self,
        input_dimension: int,
        num_classes: int,
        num_layers: int,
        dropout: float = 0.1,
        *,
        hidden_dim: int = 512,
        num_mlp_layers: int = 2,
        **factory_kwargs: FactoryKwargs
    ):
        super().__init__(
            input_dimension,
            num_classes,
            num_layers,
            dropout,
            hidden_dim=hidden_dim,
            num_mlp_layers=num_mlp_layers,
            **factory_kwargs,
        )

        self.input_parser = LinearLayerAggregator(num_layers, **factory_kwargs)
