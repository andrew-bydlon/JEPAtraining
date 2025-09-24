from typing import Optional

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, float32, nan_to_num_
from torch.nn import functional as tf

from jepa_training.utils.torch_typing import FactoryKwargs, DecayingMetric


__all__ = ["MultiLabelClassificationMetrics", "MultiClassClassificationMetrics"]


class MultiLabelClassificationMetrics(DecayingMetric):
    is_differentiable: Optional[bool] = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    thresholds: Tensor

    tp: Tensor
    fp: Tensor
    fn: Tensor
    tn: Tensor

    def __init__(
        self,
        num_classes: int,
        num_thresholds: int = 1000,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = float32,
        **kwargs,
    ):
        if device == torch.device("meta"):
            device = torch.device("cpu")
        factory_kwargs = FactoryKwargs(device=device, dtype=dtype)
        super().__init__(**factory_kwargs, **kwargs)

        self.num_classes = num_classes
        thresholds = torch.arange(0, 1 + 1 / num_thresholds, 1 / num_thresholds, **factory_kwargs)
        self.register_buffer("thresholds", thresholds, persistent=False)

        base_tensor = torch.zeros(thresholds.shape[0], num_classes, **factory_kwargs)
        self.add_state("tp", default=base_tensor.clone(), dist_reduce_fx="sum")
        self.add_state("fp", default=base_tensor.clone(), dist_reduce_fx="sum")
        self.add_state("fn", default=base_tensor.clone(), dist_reduce_fx="sum")
        self.add_state("tn", default=base_tensor.clone(), dist_reduce_fx="sum")

    def update(
        self,
        predictions: Tensor,
        labels: Tensor,
    ) -> None:
        labels = labels.to(predictions.device, dtype=torch.bool).unsqueeze(0)
        # (threshold, batch_size, num_classes)
        model_states = torch.ge(tf.sigmoid(predictions)[None], self.thresholds[:, None, None])

        # (thresholds, num_classes)
        tp = (model_states * labels).sum(dim=1)
        fp = (model_states * labels.logical_not()).sum(dim=1)
        fn = (model_states.logical_not() * labels).sum(dim=1)
        tn = (model_states.logical_not() * labels.logical_not()).sum(dim=1)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn

    @staticmethod
    def integral(x: Tensor, y: Tensor) -> Tensor:
        return torch.abs((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum(dim=0)

    @property
    def metric_keys(self) -> tuple[str, ...]:
        return ("mAP%", "AUC", "F1 (Mean)")

    def compute(self) -> dict[str, float]:
        # (threshold, num_classes)
        # Use nan handler to map precision to 1 at threshold 1.0
        precision = nan_to_num_(self.tp / (self.tp + self.fp), nan=1.0)
        recall = nan_to_num_(self.tp / (self.tp + self.fn), nan=1.0)
        true_accept_rate = nan_to_num_(self.tn / (self.tn + self.fp), nan=1.0)

        self.apply_decay()
        return {
            "mAP%": 100 * self.integral(recall, precision).mean().item(),
            "AUC": 100 * self.integral(true_accept_rate, recall).mean().item(),
            # Max of F1 values at given thresholds by event, then taking the mean.
            "F1 (Mean)": 100 * (2 * (precision * recall) / (precision + recall + 1e-7)).max(dim=0)[0].mean().item(),
        }


class MultiClassClassificationMetrics(DecayingMetric):
    is_differentiable: Optional[bool] = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    true_predictions: Tensor
    top_k_true_predictions: Tensor
    total_predictions: Tensor

    def __init__(
        self,
        num_classes: int,
        top_k: int = 3,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = float32,
        **kwargs,
    ):
        if device == torch.device("meta"):
            device = torch.device("cpu")
        factory_kwargs = FactoryKwargs(device=device, dtype=dtype)
        super().__init__(**factory_kwargs, **kwargs)

        self.num_classes = num_classes
        self.top_k = top_k

        self.add_state("true_predictions", default=torch.tensor(0.0, **factory_kwargs), dist_reduce_fx="sum")
        self.add_state("top_k_true_predictions", default=torch.tensor(0.0, **factory_kwargs), dist_reduce_fx="sum")
        self.add_state("total_predictions", default=torch.tensor(0.0, **factory_kwargs), dist_reduce_fx="sum")

    def update(
        self,
        predictions: Tensor,
        labels: Tensor,
    ) -> None:
        # (batch_size, top_k)
        top_k_predictions = predictions.argsort(dim=-1)[:, -self.top_k :]

        # (batch_size, )
        top_1_predictions = top_k_predictions[:, -1]
        # (batch_size, )
        labels = labels.to(predictions.device)

        top_k_true = torch.eq(top_k_predictions, labels.unsqueeze(dim=-1)).any(dim=-1).sum()
        top_1_true = torch.eq(top_1_predictions, labels).sum()

        self.true_predictions += top_1_true
        self.top_k_true_predictions += top_k_true
        self.total_predictions += predictions.shape[0]

    @property
    def metric_keys(self) -> tuple[str, ...]:
        return ("Accuracy", f"Top{self.top_k}Accuracy")

    def compute(self) -> dict[str, float]:
        # (threshold, num_classes)
        acc = (self.true_predictions / self.total_predictions).item()
        top_k_acc = (self.top_k_true_predictions / self.total_predictions).item()

        self.apply_decay()
        return {"Accuracy": 100 * acc, f"Top{self.top_k}Accuracy": 100 * top_k_acc}
