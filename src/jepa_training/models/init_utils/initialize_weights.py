from logging import getLogger

from torch.nn import Module, Linear, Conv1d, Conv2d, Conv3d, init as nn_init

from jepa_training.models.transformer_components.torchtune_fixes import RMSNorm, LayerNorm

logger = getLogger()

__all__ = ["transformer_initializer"]


def transformer_initializer(m: Module, std: float = 0.02) -> None:
    if isinstance(m, (Linear, Conv1d, Conv2d, Conv3d)):
        nn_init.trunc_normal_(m.weight, std=std)
        if m.bias is not None:
            nn_init.constant_(m.bias, 0)

    elif isinstance(m, (LayerNorm, RMSNorm)):
        if m.weight is not None:
            nn_init.constant_(m.weight, 1.0)
        if hasattr(m, "bias") and m.bias is not None:
            nn_init.constant_(m.bias, 0)
