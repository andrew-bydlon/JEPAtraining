from typing import Callable, Optional, Sequence

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, float32
from torch.nn import Module

from jepa_training.utils.torch_typing import FactoryKwargs

class MultiDatasetLoss(Module):
    def __init__(
        self, 
        loss_functions: Sequence[tuple[Callable[[Tensor, Tensor], Tensor], Sequence[tuple[str, int, int]]]],
        dataset_weights_dict: Optional[dict[str, float]] = None,
        device: t_device = t_device('cpu'),
        dtype: t_dtype = float32
    ):
        super().__init__()
        factory_kwargs = FactoryKwargs(device=device, dtype=dtype)
        
        self.dataset_weights_dict = dataset_weights_dict
        
        self.num_classes = max(e for _, x in loss_functions for _, _, e in x)
        
        dataset_weights = torch.ones(self.num_classes, **factory_kwargs)
        if dataset_weights_dict is not None:
            for _, dataset_info in loss_functions:
                for dataset, s, e in dataset_info:
                    dataset_weights[s: e] = dataset_weights_dict.get(dataset, 1)
        self.register_buffer('dataset_weights', dataset_weights, persistent=False)
        
        loss_positions = []
        
        for loss_function, dataset_sequence in loss_functions:
            loss_pos = torch.zeros(self.num_classes, dtype=torch.bool, device=device)
            for _, s, e in dataset_sequence:
                loss_pos[s:e] = True
            loss_positions.append((loss_function, loss_pos))
        
        self.loss_positions = loss_positions
    
    def forward(self, predictions: Tensor, labels: Tensor) -> Tensor:
        losses = []
        b, ln = predictions.shape
        assert ln == self.num_classes, f'Got unexpected number of classes from the model. Expected {self.num_classes} in loss function, got {ln}.'
        
        for loss_function, loss_pos in self.loss_positions:
            positions = torch.ne(labels, -1) * loss_pos
            loss = loss_function(predictions[positions], labels[positions], reduction='none') * self.dataset_weights.unsqueeze(0).repeat(b, 1)[positions]
            losses.append(loss.mean())
        
        return sum(losses) / len(losses)
        
        