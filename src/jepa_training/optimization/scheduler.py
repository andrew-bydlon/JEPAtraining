import math
from typing import Optional

from torch.optim import Optimizer, lr_scheduler


class CosineWeightDecaySchedule(lr_scheduler.LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        start_lr: float,
        max_lr: float,
        start_wd: float,
        final_wd: float,
        fraction_startup_flat_steps: float = 0.1,
        fraction_startup_steps: float = 0.1,
        last_epoch: int = -1,
        final_lr: float = 0.0,
    ):
        self.warmup_steps = int(fraction_startup_steps * total_steps)
        # Subset of warmup steps.
        self.flat_warmup_steps = int(fraction_startup_flat_steps * self.warmup_steps)

        self.cooldown_steps = total_steps - self.warmup_steps
        self.total_steps = total_steps

        self.start_lr = start_lr
        self.max_lr = max_lr
        self.final_lr = final_lr

        self.warmup_slope = self.max_lr - self.start_lr

        self.num_param_groups = len(optimizer.param_groups)

        for group in optimizer.param_groups:
            group["initial_lr"] = start_lr

        self.starting_wd = start_wd
        self.final_wd = final_wd
        self.increasing_wd = self.final_wd > self.starting_wd

        super().__init__(optimizer=optimizer, last_epoch=last_epoch)

        self._apply_wd_values(start_wd)

    def get_last_wd(self) -> list[float]:
        return [self._last_wd] * self.num_param_groups

    def step(self, epoch: Optional[int] = None):
        super().step()
        self.wd_step()

    def get_lr(self) -> list[float]:
        if self.last_epoch == 0:
            return [x["lr"] for x in self.optimizer.param_groups]

        if self.last_epoch < self.flat_warmup_steps:
            new_lr = self.start_lr
        elif self.last_epoch < self.warmup_steps:
            progress = (self.last_epoch - self.flat_warmup_steps) / max(1.0, self.warmup_steps - self.flat_warmup_steps)
            new_lr = self.start_lr + progress * self.warmup_slope
        else:
            # -- progress after warmup
            progress = (self.last_epoch - self.warmup_steps) / max(1.0, self.cooldown_steps)
            new_lr = max(
                self.final_lr,
                self.final_lr + (self.max_lr - self.final_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)),
            )

        return [new_lr] * self.num_param_groups

    def _apply_wd_values(self, wd_value: float) -> None:
        for group in self.optimizer.param_groups:
            if ("WD_exclude" not in group) or not group["WD_exclude"]:
                group["weight_decay"] = wd_value

    def wd_step(self) -> None:
        progress = self.last_epoch / self.total_steps
        self._last_wd = self.final_wd + (self.starting_wd - self.final_wd) * 0.5 * (1.0 + math.cos(math.pi * progress))

        self._last_wd = min(self.final_wd, self._last_wd) if self.increasing_wd else max(self.final_wd, self._last_wd)

        self._apply_wd_values(self._last_wd)
