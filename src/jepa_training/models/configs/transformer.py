from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
import json
from math import ceil
from omegaconf import DictConfig, ListConfig, OmegaConf
from typing import Literal, Optional, Sequence, Any, get_args, TypedDict

import hydra
from torch import device as t_device, dtype as t_dtype, float32, nn
from torch.nn import Module

from jepa_training.models.transformer_components.torchtune_fixes import RMSNorm, LayerNorm

__all__ = ["VitDecoderConfig", "VitEncoderConfig", "ATTN_TYPES"]

CFG_TYPING = Optional[dict[str, Any] | DictConfig]
MODALITIES = Literal["audio", "image", "video", "text"]
ATTN_TYPES = Literal["window", "causal", "block"]
NORMALIZATION_TYPES = Literal["LayerNorm", "RMSNorm"]


class MaskingDict(TypedDict):
    mask_ratio_means: tuple[float, float]  # (start, end)
    masking_std: float
    masking_bounds: tuple[float, float]  # (min, max)
    structured_mask_probabilities: tuple[float, float]  # (start, end)


def parse_dict_config(obj: Any):
    if isinstance(obj, DictConfig):
        return hydra.utils.instantiate(obj)
    return obj


@dataclass
class VitBaseConfig:
    # Transformer options
    num_layers: int = 16
    embedding_dim: int = 512
    mlp_dim: Optional[int] = None  # 4 * int(2 * dim / 3) round up to 256
    use_up_proj: bool | int = True  # Whether to use doubled MLP up projections and multiply
    num_attn_heads: int = 8
    qkv_bias: bool = False
    activation_fn: str = "SiLU"

    # Tuple of ATTN_TYPES. Default is to use attention_mask and document_lengths only (e.g. full attention).
    attn_masking: tuple[ATTN_TYPES, ...] = tuple()
    # Only used for 'window' ATTN_TYPES. 128 is the max to not affect sparsity.
    attention_window_size: int = 128
    # Only used for 'block' ATTN_TYPES. 128 is the max to not affect sparsity.
    attention_block_size: int = 256

    # Option for fine-tuning to reduce the gradients for early transformer layers.
    gradient_decay_ratio: float = 1.0

    # inner attention dropout; if non-zero, cannot use flex attention
    attention_dropout: float = 0.0
    # Dropout for attention output and MLP output.
    mlp_dropout: float = 0.0

    # rope parameters
    rope_type: Literal["RoPE", "Llama3ScaledRoPE", "Llama4ScaledRoPE", "None"] = "RoPE"
    rope_base: int = 10_000

    # GQA tech
    gqa_factor: int = 2  # Use 1 to disable

    # Flex attention
    use_flex_attention: bool = True

    # Normalization
    normalization_type: NORMALIZATION_TYPES = "RMSNorm"
    elementwise_affine: Literal["all", "hidden", "none"] = "hidden"

    threshold_to_use_float32_normalization: int = 4096

    def __post_init__(self):
        possible_mask_types = get_args(ATTN_TYPES)
        if isinstance(self.attn_masking, str):
            # Compatibility
            if self.attn_masking.endswith("_mask"):
                self.attn_masking = self.attn_masking[:-5]
            self.attn_masking = (self.attn_masking,)

        assert all(am in possible_mask_types for am in self.attn_masking)

        # Fix json serialization for a yaml file.
        for k, v in vars(self).items():
            if isinstance(v, (DictConfig, ListConfig)):
                setattr(self, k, OmegaConf.to_container(v))

            if isinstance(v, list):
                setattr(self, k, tuple(v))

        self.init_dict = deepcopy(vars(self))

    @property
    def ffn_dim(self) -> int:
        if self.mlp_dim is not None:
            return self.mlp_dim

        ffn_dim = 4 * int(2 * self.embedding_dim / 3)
        return ceil(ffn_dim / 256) * 256

    @property
    def head_dim(self) -> int:
        return self.embedding_dim // self.num_attn_heads

    @property
    def kv_embedding_dim(self) -> int:
        return self.embedding_dim // self.gqa_factor

    @property
    def kv_head_dim(self) -> int:
        return self.head_dim // self.gqa_factor

    @property
    def kv_num_attn_heads(self) -> int:
        return self.num_attn_heads // self.gqa_factor

    @property
    def activation_function(self) -> Module:
        return getattr(nn, self.activation_fn)()

    def get_normalization_module(
        self,
        dimension: Optional[int] = None,
        *,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = float32,
        output: bool = False,
    ) -> Module:

        dimension_int: int = self.embedding_dim if dimension is None else dimension
        elementwise_affine = self.elementwise_affine == "all" if output else self.elementwise_affine != "none"

        kwargs = dict(
            normalized_shape=dimension_int,
            elementwise_affine=elementwise_affine,
            device=device,
            dtype=dtype,
            run_as_float32=self.embedding_dim < self.threshold_to_use_float32_normalization,
        )
        if self.normalization_type == "LayerNorm":
            return LayerNorm(**kwargs)
        elif self.normalization_type == "RMSNorm":
            return RMSNorm(**kwargs)
        else:
            raise KeyError(
                f"Expected normalization_type to be in {get_args(NORMALIZATION_TYPES)}. Got {self.normalization_type}."
            )

    @cached_property
    def attn_masking_set(self) -> set[str]:
        return set(self.attn_masking)

    def __repr__(self) -> str:
        return json.dumps(self.init_dict, indent=4, sort_keys=True)


@dataclass(repr=False)
class VitDecoderConfig(VitBaseConfig):
    model_type = "VitDecoder"

    # Encoder handoffs
    encoder_embedding_dim: int = 1024
    encoder_sequence_length: int = 1024

    @property
    def full_sequence_length(self) -> int:
        return self.encoder_sequence_length


@dataclass(repr=False)
class VitEncoderConfig(VitBaseConfig):
    model_type = "VisionTransformerEncoder"

    input_patch_size: tuple[int, int] = (
        16,
        16,
    )  # kernel shape of patch embedding
    input_stride_size: tuple[int, int] = (16, 16)  # stride of patch embedding

    # Input parameters
    supported_modalities: Sequence[str] = ("audio",)
    tokenized_modalities: Sequence[str] = tuple()

    audio_input_shape: tuple[int, int] = (1024, 128)
    audio_output_channels_intermediate: Optional[int] = None

    image_channels: int = 3
    image_output_channels_intermediate: Optional[int] = None

    video_channels: int = 3
    video_output_channels_intermediate: Optional[int] = None
    video_tubelet_size: int = 2

    num_text_tokens: int = 32_000

    # Transformer options
    embedding_dim: int = 1024
    num_attn_heads: int = 16

    # Masking parameters
    masking_parameters: MaskingDict = field(
        default_factory=lambda: MaskingDict(
            mask_ratio_means=(0.675, 0.8),
            masking_std=0.05,
            masking_bounds=(0.63, 0.85),
            structured_mask_probabilities=(0.1, 0.8),
        )
    )

    num_training_steps: int = 100_000

    # Padding: Required proportion to attend to.
    padding_threshold: float = 1.0

    # Conv1d Options, from MAE
    use_pos_conv1d: bool = False
    pos_conv1d_kernel: int = 128
    pos_conv1d_groups: int = 16

    def __post_init__(self):
        super().__post_init__()

        assert (
            self.pos_conv1d_kernel % 2 == 0
        ), f"pos_conv1d_kernel needs to be even for padding. Got {self.pos_conv1d_kernel}"

    def input_to_output_conv2d(
        self, input_size: tuple[int, int], kernel_size: tuple[int, int], stride_size: tuple[int, int]
    ) -> tuple[int, int]:
        (seq_input, ker_s, str_s), (feature_input, ker_f, str_f) = zip(input_size, kernel_size, stride_size)
        return (
            self.conv_output_size(dim=seq_input, kernel=ker_s, stride=str_s),
            self.conv_output_size(dim=feature_input, kernel=ker_f, stride=str_f),
        )

    @property
    def audio_output_channels(self) -> int:
        if self.audio_output_channels_intermediate is not None:
            return self.audio_output_channels_intermediate

        return self.embedding_dim

    @property
    def image_output_channels(self) -> int:
        if self.image_output_channels_intermediate is not None:
            return self.image_output_channels_intermediate

        return self.embedding_dim

    @property
    def video_output_channels(self) -> int:
        if self.video_output_channels_intermediate is not None:
            return self.video_output_channels_intermediate

        return self.embedding_dim

    @property
    def patch_output_size(self) -> tuple[int, int]:
        return self.input_to_output_conv2d(self.audio_input_shape, self.input_patch_size, self.input_stride_size)

    @property
    def full_sequence_length(self) -> int:
        a, b = self.patch_output_size
        return a * b

    @staticmethod
    def conv_output_size(dim: int, kernel: int, stride: int, padding: int = 0, dilation: int = 1):
        return int((dim + 2 * padding - dilation * (kernel - 1) + 1) / stride + 1)
