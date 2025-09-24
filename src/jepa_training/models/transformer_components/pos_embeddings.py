import logging
import math
from typing import Optional, override

import torch
from torch import Tensor, device as t_device
from torch.nn import Module


__all__ = ["RoPE", "Llama3ScaledRoPE", "Llama4ScaledRoPE"]

logger = logging.getLogger(__name__)


class RopeBase(Module):
    cache: Tensor
    """
    This class modifies the torchtune variant to work with input_pos.

    Args:
        dim (int): Embedding dimension. This is usually set to the dim of each
            head in the attention module computed as ``embed_dim // num_heads``
        max_seq_len (int): Maximum expected sequence length for the
            model, if exceeded the cached freqs will be recomputed
        base (int): The base for the geometric progression used to compute
            the rotation angles
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        base: int = 10_000,
        device: t_device = t_device("cpu"),
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        self.device = t_device("cpu") if device == t_device("meta") else device
        self.current_rope_cache: Optional[Tensor] = None

    def rope_init(self):
        raise NotImplementedError("RopeBase is not meant to be used. Choose RoPE or Llama{3..4}ScaledRoPE instead.")

    def extra_repr(self) -> str:
        return f"dim={self.dim}, max_seq_len={self.max_seq_len}, base={self.base}"

    def _maybe_rebuild_cache(self, length: int):
        if length > self.cache.shape[0]:
            logger.info(f"Length {length} exceeded cache size {self.cache.shape[0]}. Rebuilding.")
            self.max_seq_len = length
            device = self.cache.device
            self.rope_init()
            self.cache.to(device)

    def build_current_cache(
        self,
        s: int,
        *,
        input_pos: Optional[Tensor] = None,
        assign: bool = False,
    ) -> Tensor:

        # extract the values based on whether input_pos is set or not
        if input_pos is None:
            self._maybe_rebuild_cache(s)
            rope_cache = self.cache[:s]
        else:
            b, ip_s = input_pos.shape
            self._maybe_rebuild_cache(ip_s)
            rope_cache = self.cache[:ip_s].unsqueeze(0).repeat(b, 1, 1, 1)[input_pos]

        if assign:
            self.current_rope_cache = rope_cache

        return rope_cache

    def clear_current_cache(self):
        self.current_rope_cache = None

    # @torch.autocast(device_type="cuda", enabled=False)
    def forward(self, x: Tensor, *, input_pos: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x (Tensor): input tensor with shape
                ``[b, s, n_h, h_d]``
            input_pos (Optional[Tensor]): Optional tensor which contains the position ids
                of each token. During training, this is used to indicate the positions
                of each token relative to its sample when packed, shape [b, s].
                During inference, this indicates the position of the current token.
                If none, assume the index of the token is its position id. Default is None.

        Returns:
            Tensor: output tensor with shape ``[b, s, n_h, h_d]``

        Notation used for tensor shapes:
            - b: batch size
            - s: sequence length
            - n_h: num heads
            - h_d: head dim
        """

        # extract the values based on whether input_pos is set or not
        if isinstance(self.current_rope_cache, Tensor):
            rope_cache = self.current_rope_cache
        else:
            rope_cache = self.build_current_cache(x.shape[1], input_pos=input_pos)

        # reshape input; the last dimension is used for computing the output.
        # tensor has shape [b, s, n_h, h_d // 2, 2]
        xshaped = x.reshape(*x.shape[:-1], -1, 2)

        # reshape the cache for broadcasting
        # tensor has shape [b, s, 1, h_d // 2, 2] if packed samples,
        # otherwise has shape [1, s, 1, h_d // 2, 2]
        rope_cache = rope_cache.view(-1, xshaped.size(1), 1, xshaped.size(3), 2)

        # tensor has shape [b, s, n_h, h_d // 2, 2]
        x_out = torch.stack(
            [
                xshaped[..., 0] * rope_cache[..., 0] - xshaped[..., 1] * rope_cache[..., 1],
                xshaped[..., 1] * rope_cache[..., 0] + xshaped[..., 0] * rope_cache[..., 1],
            ],
            -1,
        )

        # tensor has shape [b, s, n_h, h_d]
        x_out = x_out.flatten(3)
        return x_out.type_as(x)


class RoPE(RopeBase):
    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        base: int = 10_000,
        device: t_device = t_device("cpu"),
    ) -> None:
        super().__init__(dim=dim, max_seq_len=max_seq_len, base=base, device=device)
        self.rope_init()

    @override
    def rope_init(self):
        theta = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, device=self.device)[: (self.dim // 2)].float() / self.dim)
        )
        self.register_buffer("theta", theta, persistent=False)
        self.build_rope_cache(self.max_seq_len)

    def build_rope_cache(self, max_seq_len: int = 4096) -> None:
        # Create position indexes `[0, 1, ..., max_seq_len - 1]`
        seq_idx = torch.arange(max_seq_len, device=self.device)

        # Outer product of theta and position index; output tensor has
        # a shape of [max_seq_len, dim // 2]
        idx_theta = torch.einsum("i, j -> ij", seq_idx, self.theta).float()

        # cache includes both the cos and sin components and so the output shape is
        # [max_seq_len, dim // 2, 2]
        cache = torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1)
        self.register_buffer("cache", cache, persistent=False)


class Llama3ScaledRoPE(RopeBase):
    cache: Tensor
    """
    This class implements Rotary Positional Embeddings (RoPE)
    proposed in https://arxiv.org/abs/2104.09864 with additional
    scaling from https://github.com/meta-llama/llama-models/blob/
        dc42f22a3b05502e7296402b019a51f57fa045c9/models/llama3_1.

    In this implementation we cache the embeddings for each position upto
    ``max_seq_len`` by computing this during init.

    Default scaling factors are from the following Meta-Llama code:
    https://github.com/meta-llama/llama-models/blob/dc42f22a3b05502e7296402b019a51f57fa045c9/
        models/llama3_1/api/model.py#L41

    Args:
        dim (int): Embedding dimension. This is usually set to the dim of each
            head in the attention module computed as ````embed_dim`` // ``num_heads````
        max_seq_len (int): Maximum expected sequence length for the
            model, if exceeded the cached freqs will be recomputed
        base (int): The base for the geometric progression used to compute
            the rotation angles
        scale_factor (int): scaling factor for theta. Default: 8
        low_freq_factor (int): low frequency factor for scaling theta. Default: 1
        high_freq_factor (int): high frequency factor for scaling theta. Default: 4
        old_context_len (int): old context length for scaling theta. Default: 8192
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        base: int = 10_000,
        scale_factor: float = 8,
        low_freq_factor: float = 1,
        high_freq_factor: float = 4,
        old_context_len: int = 8192,
        device: t_device = t_device("cpu"),
    ) -> None:
        super().__init__(dim=dim, max_seq_len=max_seq_len, base=base, device=device)

        self.scale_factor = scale_factor
        self.low_freq_factor = low_freq_factor
        self.high_freq_factor = high_freq_factor
        self.old_context_len = old_context_len

        self.rope_init()

    @override
    def rope_init(self):
        """
        Warning: this is called in recipes before torch.compile,
        so that the cache is built in advance.
        """
        freqs = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, device=self.device)[: (self.dim // 2)].float() / self.dim)
        )

        # If we're on meta device return early.
        # We can't apply scaling until freqs is filled with real data
        if freqs.is_meta:
            return

        theta = self.apply_scaling(
            freqs,
            self.scale_factor,
            self.low_freq_factor,
            self.high_freq_factor,
            self.old_context_len,
        )
        self.register_buffer("theta", theta, persistent=False)
        self.build_rope_cache(self.max_seq_len)

    def build_rope_cache(self, max_seq_len: int = 4096) -> None:
        # Create position indexes `[0, 1, ..., max_seq_len - 1]`
        seq_idx = torch.arange(max_seq_len, device=self.device)

        # Outer product of theta and position index; output tensor has
        # a shape of [max_seq_len, dim // 2]
        idx_theta = torch.einsum("i, j -> ij", seq_idx, self.theta).float()

        # cache includes both the cos and sin components and so the output shape is
        # [max_seq_len, dim // 2, 2]
        cache = torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1)
        self.register_buffer("cache", cache, persistent=False)

    def apply_scaling(
        self,
        freqs: Tensor,
        scale_factor: float,
        low_freq_factor: float,
        high_freq_factor: float,
        old_context_len: int,
    ):

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        new_freqs = []
        for freq in freqs:
            wavelen = 2 * math.pi / freq
            if wavelen < high_freq_wavelen:
                new_freqs.append(freq)
            elif wavelen > low_freq_wavelen:
                new_freqs.append(freq / scale_factor)
            else:
                assert low_freq_wavelen != high_freq_wavelen
                smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                new_freqs.append((1 - smooth) * freq / scale_factor + smooth * freq)
        return torch.tensor(new_freqs, dtype=freqs.dtype, device=freqs.device)


class Llama4ScaledRoPE(Llama3ScaledRoPE):
    """
    This class implements Rotary Positional Embeddings (RoPE)
    proposed in https://arxiv.org/abs/2104.09864 with additional
    scaling from https://github.com/meta-llama/llama-models/blob/
        dc42f22a3b05502e7296402b019a51f57fa045c9/models/llama3_1.

    In this implementation we cache the embeddings for each position upto
    ``max_seq_len`` by computing this during init.

    Note that this class is identical to :class:`~torchtune.models.llama4.Llama3ScaledRoPE`,
        but with different default values
    for scaling factors, as set for Llama4 Scout. See the meta-llama reference code here:

    https://github.com/meta-llama/llama-models/blob/28fa4e3b287e84f6a6a92aab3c931f7479c827c1/
        models/llama4/args.py#L100-L107

    Args:
        dim (int): Embedding dimension. This is usually set to the dim of each
            head in the attention module computed as ````embed_dim`` // ``num_heads````
        max_seq_len (int): Maximum expected sequence length for the
            model, if exceeded the cached freqs will be recomputed
        base (int): The base for the geometric progression used to compute
            the rotation angles
        scale_factor (Optional[float]): scaling factor for theta. Default: 16.0
        low_freq_factor (Optional[float]): low frequency factor for scaling theta. Default: 1.0
        high_freq_factor (Optional[float]): high frequency factor for scaling theta. Default: 1.0
        old_context_len (Optional[int]): old context length for scaling theta. Default: 8192
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 10_485_760,
        base: int = 500_000,
        scale_factor: float = 16.0,
        low_freq_factor: float = 1.0,
        high_freq_factor: float = 1.0,
        old_context_len: int = 8192,
        device: t_device = t_device("cpu"),
    ) -> None:
        super().__init__(
            dim=dim,
            max_seq_len=max_seq_len,
            base=base,
            device=device,
            scale_factor=scale_factor,
            low_freq_factor=low_freq_factor,
            high_freq_factor=high_freq_factor,
            old_context_len=old_context_len,
        )
