from functools import cached_property
from typing import TypedDict, Any, Optional, override, Union, Callable

import torch
from torch import Tensor, device as t_device, dtype as t_dtype, bfloat16, float32
from torch.nn import ModuleList
from torch.nn.modules.module import _addindent
from torchmetrics import Metric


class FactoryKwargs(TypedDict):
    device: t_device
    dtype: t_dtype


def store_as_dtype(obj: dict[str, Any], dtype: t_dtype = bfloat16) -> dict[str, Any]:
    new_obj = dict()
    for k, v in obj.items():
        if isinstance(v, dict):
            new_obj[k] = store_as_dtype(obj[k], dtype=dtype)
        elif isinstance(obj[k], Tensor):
            new_obj[k] = v.to(dtype=dtype)
        else:
            new_obj[k] = v

    return new_obj


class ModuleListRepr(ModuleList):
    @cached_property
    def repr_str(self) -> str:
        """Return a custom repr for ModuleList that compresses repeated module representations."""
        list_of_reprs = [repr(item) for item in self]
        if len(list_of_reprs) == 0:
            return self._get_name() + "()"

        list_of_reprs_dict_int: dict[str, list[int]] = {k: [] for k in set(list_of_reprs)}
        for idx, rep in enumerate(list_of_reprs):
            list_of_reprs_dict_int[rep].append(idx)

        list_of_reprs_dict: dict[str, list[str]] = {k: [] for k in set(list_of_reprs)}
        for rep, idx_list in list_of_reprs_dict_int.items():
            new_idx_list = []
            current = [idx_list[0]]
            for idx in idx_list[1:]:
                if idx - current[-1] > 1:
                    if len(current) == 1:
                        new_idx_list.append(str(current[0]))
                    else:
                        new_idx_list.append(f"{current[0]}-{current[-1]}")

                    current = [idx]
                else:
                    current.append(idx)
            else:
                if len(current) == 1:
                    new_idx_list.append(str(current[0]))
                else:
                    new_idx_list.append(f"{current[0]}-{current[-1]}")

            list_of_reprs_dict[rep] = new_idx_list

        list_of_reprs_dict = dict(sorted(list_of_reprs_dict.items(), key=lambda x: x[1][0]))

        lines = []
        main_str = self._get_name() + "("
        for b, indices in list_of_reprs_dict.items():
            local_repr = f"({','.join(indices)}): {b}"  # default repr

            local_repr = _addindent(local_repr, 2)
            lines.append(local_repr)

        main_str += "\n  " + "\n  ".join(lines) + "\n"
        main_str += ")"
        return main_str

    def __repr__(self):
        return self.repr_str


class DecayingMetric(Metric):
    is_differentiable: Optional[bool] = True
    higher_is_better: Optional[bool] = False
    full_state_update: bool = False

    train_stats_decay: Tensor

    def __init__(
        self,
        train_stats_decay: float = 0.99**100,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = float32,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self._decay_states: list[str] = []
        self.training_stat_decay = train_stats_decay

        self.register_buffer(
            "train_stats_decay", torch.tensor(train_stats_decay, device=device, dtype=dtype), persistent=False
        )

    @override
    def add_state(
        self,
        name: str,
        default: Union[list, Tensor],
        dist_reduce_fx: Optional[Union[str, Callable]] = None,
        persistent: bool = False,
    ) -> None:
        super().add_state(name, default, dist_reduce_fx, persistent)
        self._decay_states.append(name)

    def apply_decay(self):
        if self.training:
            for attribute in self._decay_states:
                val = getattr(self, attribute)
                setattr(self, attribute, val * self.training_stat_decay)
