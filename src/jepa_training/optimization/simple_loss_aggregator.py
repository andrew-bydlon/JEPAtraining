from typing import Optional

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, float32

from jepa_training.utils.torch_typing import FactoryKwargs, DecayingMetric


__all__ = ["LossAggregator"]


class LossAggregator(DecayingMetric):
    is_differentiable: Optional[bool] = True
    higher_is_better: Optional[bool] = False
    full_state_update: bool = False

    train_stats_decay: Tensor

    total_loss: Tensor
    num_frames: Tensor

    def __init__(self, device: t_device = t_device("cpu"), dtype: t_dtype = float32, **kwargs):
        if device == torch.device("meta"):
            device = torch.device("cpu")
        factory_kwargs = FactoryKwargs(device=device, dtype=dtype)

        super().__init__(**factory_kwargs, **kwargs)

        base_tensor = torch.tensor(0.0, **factory_kwargs)
        self.add_state("total_loss", default=base_tensor.clone(), dist_reduce_fx="sum")
        self.add_state("num_frames", default=base_tensor.clone(), dist_reduce_fx="sum")

    def update(
        self,
        unaggregated_loss: Tensor,
    ) -> None:

        loss_update = unaggregated_loss.sum()
        frame_update = unaggregated_loss.numel()

        self.total_loss += loss_update
        self.num_frames += frame_update

    def compute(self) -> Tensor:
        self.apply_decay()
        return self.total_loss / self.num_frames
