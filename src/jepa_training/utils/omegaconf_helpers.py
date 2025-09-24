from omegaconf import OmegaConf, DictConfig


__all__ = ["OmegaConf", "DictConfig"]


def multiply_ints(*args: int) -> int:
    assert all(isinstance(x, int) for x in args)
    from math import prod

    return prod(args)


def add_ints(*args: int) -> int:
    assert all(isinstance(x, int) for x in args)
    return sum(args)


OmegaConf.register_new_resolver("multiply", multiply_ints)
OmegaConf.register_new_resolver("add", add_ints)
