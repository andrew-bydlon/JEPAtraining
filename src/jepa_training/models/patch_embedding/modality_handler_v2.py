from dataclasses import dataclass
from functools import cached_property
import logging
from typing import Optional, TypedDict

from numpy.random import randint
import torch
from torch import Tensor, device as t_device, dtype as t_dtype
from torch.nn import Module, Conv2d, Conv3d, AvgPool1d, AvgPool2d, AvgPool3d, Embedding, Identity, Linear, Sequential
from torch.nn.utils.parametrizations import weight_norm

from jepa_training.models.configs.transformer import VitEncoderConfig
from jepa_training.utils.torch_typing import FactoryKwargs

__all__ = ["MaskingMetrics", "MaskingModule2D", "MultimodalPatchEmbedding", "PatchEmbeddingOutput"]

logger = logging.getLogger(__name__)
NestedTensor = torch.nested._internal.nested_tensor.NestedTensor


class MaskingMetrics(TypedDict):
    mask_ratio: float
    struct_mask_rate: float


@dataclass
class MaskingModule2DOutput:
    pretrain_mask: Optional[Tensor]
    masking_metrics: MaskingMetrics
    structured_masking_indices: Optional[Tensor]


@dataclass
class MaskingModule3DOutput:
    pretrain_mask: Optional[Tensor]
    masking_metrics: MaskingMetrics
    structured_masking_indices: Optional[Tensor]


@dataclass
class PatchEmbeddingOutput:
    patches: Tensor
    attention_mask: Optional[Tensor]
    document_lengths: Optional[NestedTensor]
    sub_document_lengths: Optional[NestedTensor]
    masking_data: MaskingModule2DOutput | MaskingModule3DOutput

    @property
    def pretrain_mask(self) -> Optional[Tensor]:
        return self.masking_data.pretrain_mask

    @property
    def masking_metrics(self) -> MaskingMetrics:
        return self.masking_data.masking_metrics

    @property
    def encoder_tuple(
        self,
    ) -> tuple[
        Tensor, Optional[Tensor], Optional[Tensor], Optional[NestedTensor], Optional[NestedTensor], MaskingMetrics
    ]:
        return (
            self.patches,
            self.attention_mask,
            self.pretrain_mask,
            self.document_lengths,
            self.sub_document_lengths,
            self.masking_metrics,
        )


class MaskingModule2D(Module):
    def __init__(
        self,
        cfg: VitEncoderConfig,
        current_step: int = 0,
        mask_logging_count: int = 10,  # 1 extra log @ 0
        random_cache_size: int = 500,
        fixed_dev_step: float = 0.5,
        always_mask_attention: bool = True,
    ):
        super().__init__()

        self.config = cfg

        self.current_step = current_step
        self.total_steps = cfg.num_training_steps
        self.log_count = mask_logging_count

        self.masking = self.config.masking_parameters
        self.random_cache_size = random_cache_size
        self.random_cache: list[float] = []

        self.fixed_dev_step = fixed_dev_step

    def extra_repr(self):
        return ", ".join(f"{k}: {v}" for k, v in self.masking.items())

    def rebuild_random_cache(self) -> list[float]:
        return torch.clamp(
            torch.randn(self.random_cache_size) * self.masking["masking_std"] + self.mean_mask_rate,
            *self.masking["masking_bounds"],
        ).tolist()

    def pop_cache(self) -> float:
        if not self.random_cache:
            self.random_cache = self.rebuild_random_cache()

        return self.random_cache.pop()

    @cached_property
    def mask_tracking(self) -> dict[int, str]:
        indices = [int(i * ((self.total_steps - 1) / self.log_count)) for i in range(self.log_count + 1)]
        return {i: f"{int(j * 100 / self.log_count)}%" for j, i in enumerate(indices)}

    @property
    def progress(self) -> float:
        if self.training:
            return self.current_step / self.total_steps
        else:
            return self.fixed_dev_step

    def _current_prob(self, start: float, end: float) -> float:
        return start + (end - start) * self.progress

    @property
    def mean_mask_rate(self) -> float:
        return self._current_prob(*self.masking["mask_ratio_means"])

    @property
    def mask_ratio(self) -> float:
        return self.pop_cache() if self.training else self.mean_mask_rate

    @property
    def structured_prob(self) -> float:
        smin, smax = self.masking["structured_mask_probabilities"]
        return min(self._current_prob(smin, smax), smax)

    def structured_masking_indices(self, count: int, device: torch.device) -> Tensor:
        return torch.le(torch.rand(count, device=device), self.structured_prob)

    @staticmethod
    def random_masking_base(mask: Tensor, mask_count: int, attn_mask: Optional[Tensor] = None) -> Tensor:
        B, H, W = mask.shape

        flatten_mask = mask.flatten(start_dim=1)

        random_values = torch.rand_like(flatten_mask.float())

        if attn_mask is not None:
            attn_mask = attn_mask.flatten(start_dim=1)
            random_values[attn_mask.logical_not()] = -torch.inf

        indices = torch.argsort(random_values, dim=1)
        flatten_mask[torch.arange(mask.shape[0]).unsqueeze(-1), indices[:, :mask_count]] = True

        return flatten_mask.reshape(B, H, W)

    @staticmethod
    def random_masking_attn(mask: Tensor, attn_mask: Tensor, mask_count: int) -> Tensor:
        B, H, W = mask.shape
        S = H * W
        flatten_mask = mask.flatten(start_dim=1)

        random_values = torch.rand_like(flatten_mask.float())
        indices = torch.argsort(random_values, dim=1)

        attn_mask = attn_mask.flatten(start_dim=1)
        attn_pos = attn_mask.sum(dim=-1)
        real_mask_count = torch.clamp(torch.ceil(mask_count * attn_pos / S).int(), max=mask_count)

        for idx, (r, mc, a, p) in enumerate(zip(indices, real_mask_count, attn_mask, attn_pos)):
            flatten_mask[idx, r[r < p][:mc]] = True
            flatten_mask[idx, r[r >= p][: mask_count - mc]] = True

        return flatten_mask.reshape(B, H, W)

    @staticmethod
    def random_masking_documents(mask: Tensor, document_lengths: NestedTensor, mask_count: int) -> Tensor:
        B, H, W = mask.shape
        S = H * W

        device = mask.device

        # (B, S)
        flatten_mask = mask.flatten(start_dim=1)

        random_values = torch.rand_like(flatten_mask.float())
        indices = torch.argsort(random_values, dim=1)

        # The number of masks each sample should get if it were a singleton.
        masks_by_documents = torch.ceil(mask_count * document_lengths / S).int()

        positions, current_masking = torch.tensor(0, device=device), torch.tensor(0, device=device)

        # This part is slow, but difficult to tensorize.
        for idx, (ind, dl, mbd) in enumerate(zip(indices, document_lengths, masks_by_documents)):
            # Partially done this way for typing, but speed is equivalent to setting to 0.
            pos, curr_mask = positions.clone(), current_masking.clone()
            # Take each individual sample length and mask count.
            for s_dl, m_doc in zip(dl, mbd):
                mc = torch.clamp(m_doc, max=mask_count - curr_mask)
                curr_mask += mc
                flatten_mask[idx, ind[(pos <= ind) * (ind < (pos + s_dl))][:mc]] = True
                pos += s_dl
            am = mask_count - curr_mask
            if am:
                flatten_mask[idx, ind[pos <= ind][: mask_count - curr_mask]] = True

        return flatten_mask.reshape(B, H, W)

    def random_masking(
        self, mask: Tensor, attn_mask: Optional[Tensor], document_lengths: Optional[NestedTensor], mask_count: int
    ) -> Tensor:
        if document_lengths is not None:
            return self.random_masking_documents(mask, document_lengths, mask_count)

        if attn_mask is not None:
            return self.random_masking_attn(mask, attn_mask, mask_count)

        return self.random_masking_base(mask, mask_count)

    @staticmethod
    def _flat_attn_mask(attn_mask: Optional[Tensor], dim=-1) -> Optional[Tensor]:
        if attn_mask is None:
            return attn_mask
        return attn_mask.logical_not().all(dim=dim)

    @staticmethod
    def _random_structured_mask_tensorial(
        shape: tuple[int, int],
        mask_count: int,
        priority_mask: Optional[Tensor],
        pre_masked: Optional[Tensor],
        device: t_device,
    ) -> Tensor:

        random_values = torch.rand(*shape, device=device)

        if priority_mask is not None:
            random_values[priority_mask] = -torch.inf

        if pre_masked is not None:
            random_values[pre_masked] = torch.inf

        indices = torch.argsort(random_values, dim=1)[:, :mask_count]

        mask = torch.zeros(*shape, dtype=torch.bool, device=device)
        for idx, inds in enumerate(indices):
            mask[idx, inds] = True

        """
        This doesn't seem to work as intended, so I reverted to the non-tensorial version above:

        indices = torch.argsort(random_values, dim=1)
        mask[:, :mask_count] = True
        mask = mask.gather(dim=1, index=indices)
        """
        return mask

    def structured_masking_base(self, mask: Tensor, mask_count: int, attn_mask: Optional[Tensor] = None) -> Tensor:
        B, H, W = mask.shape
        device = mask.device

        # Counts. Start with H by default for audio.
        max_w_mask = mask_count // H

        w_mask_count = randint(max_w_mask + 1)
        h_mask_count = (mask_count - w_mask_count * H) // (W - w_mask_count)
        r_mask_count = mask_count - w_mask_count * H - h_mask_count * (W - w_mask_count)

        # Create masks of width and height separately.
        w_mask = self._random_structured_mask_tensorial(
            (B, W), w_mask_count, priority_mask=self._flat_attn_mask(attn_mask, dim=-2), pre_masked=None, device=device
        )
        h_mask = self._random_structured_mask_tensorial(
            (B, H), h_mask_count, priority_mask=self._flat_attn_mask(attn_mask, dim=-1), pre_masked=None, device=device
        )

        # Full mask = h or w masked, full shape
        full_mask = h_mask.unsqueeze(-1) + w_mask.unsqueeze(1)
        flat_mask = full_mask.flatten(start_dim=1)

        # Random masking, to ensure equal mask sizes for batching
        if r_mask_count > 0:
            random_mask = self._random_structured_mask_tensorial(
                (B, H * W),
                r_mask_count,
                priority_mask=None if attn_mask is None else attn_mask.flatten(start_dim=1).logical_not(),
                pre_masked=flat_mask,
                device=device,
            )
            flat_mask += random_mask

        return flat_mask.reshape(B, H, W)

    def structured_masking_attn(self, mask: Tensor, attn_mask: Tensor, mask_count: int) -> Tensor:
        B, H, W = mask.shape
        device = mask.device

        # Get the original height and width of the object
        S = H * W

        org_H = H - attn_mask.logical_not().all(dim=-1).sum(dim=-1)
        org_W = W - attn_mask.logical_not().all(dim=-2).sum(dim=-1)
        attn_pos = attn_mask.sum(dim=-1).sum(dim=-1)

        real_mask_count = torch.ceil(mask_count * attn_pos / S).int()

        max_w_count = real_mask_count // org_H
        w_count = torch.round(torch.rand(B, device=device) * max_w_count).int()
        h_count = (real_mask_count - w_count * org_H) // (org_W - w_count)
        r_count = real_mask_count - w_count * org_H - h_count * (org_W - w_count)
        m_count = mask_count - real_mask_count

        for idx, (m, a, h, w, wc, hc, rc, mc, p) in enumerate(
            zip(mask, attn_mask, org_H, org_W, w_count, h_count, r_count, m_count, attn_pos)
        ):
            # Structured masking
            sm = m[a].reshape(h, w)
            w_mask = torch.randperm(w, device=device)[:wc]
            h_mask = torch.randperm(h, device=device)[:hc]
            sm[:, w_mask] = True
            sm[h_mask] = True

            # Filling in remainder
            smn = sm.logical_not()
            unmasked = smn.sum()
            indices = torch.argsort(torch.rand(unmasked, device=device))
            new_unmasked = torch.zeros(unmasked, device=device, dtype=torch.bool)
            new_unmasked[indices[:rc]] = True
            sm[smn] = new_unmasked

            mask[idx, a] = sm.flatten()

            # Attention Masked Components
            aln = a.logical_not()
            mm = m[aln]
            ms = mm.shape[0]
            indices = torch.argsort(torch.rand(ms, device=device))
            mm[indices[:mc]] = True
            mask[idx, aln] = mm

        return mask

    @staticmethod
    def structured_masking_documents(mask: Tensor, document_lengths: NestedTensor, mask_count: int) -> Tensor:
        B, H, W = mask.shape
        S = H * W
        device = mask.device

        # Assume that only H (e.g. time for LFBEs in audio) is sample packed.
        masks_by_documents = torch.ceil(mask_count * document_lengths / S).int()

        height_document_lengths = (document_lengths / W).int()
        full_height_dl = height_document_lengths.sum(dim=-1)

        height_masking_max = torch.ceil(masks_by_documents / W).int()
        height_masking_distribution = torch.rand(B, 1, device=device)
        height_masking = (height_masking_distribution * height_masking_max).int()
        attn_height_masking = (height_masking_distribution.squeeze(1) * (H - full_height_dl)).int()

        positions, current_masking = torch.tensor(0, device=device), torch.tensor(0, device=device)

        for idx, (m, dl, mbd, hm, ahm, hdl, fhdl) in enumerate(
            zip(
                mask,
                document_lengths,
                masks_by_documents,
                height_masking,
                attn_height_masking,
                height_document_lengths,
                full_height_dl,
            )
        ):
            pos, curr_mask = positions.clone(), current_masking.clone()
            # Full index set
            indices = torch.randperm(H, device=device)

            # Masking positions by height index.
            for m_doc, s_hm, s_hdl in zip(mbd, hm, hdl):
                mc = torch.clamp(s_hm, max=(mask_count - curr_mask) // W)
                m[indices[(pos <= indices) * (indices < pos + s_hdl)][:mc]] = True
                curr_mask += mc * W
                pos += s_hdl

            # Mask attention region.
            mc = torch.clamp(ahm, max=(mask_count - curr_mask) // W)
            m[indices[pos <= indices][:mc]] = True
            curr_mask += mc * W

            # Masking positions by width index. Mask as much width as possible.
            full_width_unmask = H - (curr_mask // W)
            max_width = (mask_count - curr_mask) // full_width_unmask
            curr_mask += max_width * full_width_unmask
            m[:, torch.randperm(W, device=device)[:max_width]] = True

            random_masking = mask_count - curr_mask
            unmasked = S - curr_mask

            rand_mask_region = torch.zeros(unmasked, device=device, dtype=torch.bool)
            rand_mask_region[torch.argsort(torch.rand_like(rand_mask_region, dtype=torch.float32))[:random_masking]] = (
                True
            )

            m[m.logical_not()] = rand_mask_region
            mask[idx] = m

        return mask

    def structured_masking(
        self, mask: Tensor, attn_mask: Optional[Tensor], document_lengths: Optional[NestedTensor], mask_count: int
    ) -> Tensor:
        if document_lengths is not None:
            return self.structured_masking_documents(mask, document_lengths, mask_count)

        if attn_mask is not None:
            return self.structured_masking_attn(mask, attn_mask, mask_count)

        return self.structured_masking_base(mask, mask_count)

    def _update_curriculum(self, mask_ratio: float) -> None:
        if self.training:
            if self.current_step in self.mask_tracking:
                struct_start, struct_end = self.masking["structured_mask_probabilities"]
                logger.info(
                    f"Masking is {self.mask_tracking[self.current_step]} complete.\n"
                    f"Current masking ratio is {mask_ratio:.6f} from N(mu={self.mean_mask_rate:.6f}, "
                    f"sigma={self.masking['masking_std']})."
                    f"\nCurrent structured masking prob is {self.structured_prob:.6f} from "
                    f"{struct_start} -> {struct_end}."
                )
            self.current_step += 1

    def parse_indices(
        self, attn_mask: Optional[Tensor], doc_lengths: Optional[NestedTensor], boolean: Tensor
    ) -> tuple[Optional[Tensor], Optional[NestedTensor]]:
        if doc_lengths is not None:
            mod_doc_lengths = torch.nested.nested_tensor(
                [doc_lengths[idx] for idx in boolean.nonzero().squeeze(1)], layout=torch.jagged
            )
            assert isinstance(mod_doc_lengths, NestedTensor)
            return None, mod_doc_lengths

        if attn_mask is not None:
            return attn_mask[boolean], None

        return None, None

    def forward(
        self, source: Tensor, attention_mask: Optional[Tensor] = None, document_lengths: Optional[NestedTensor] = None
    ) -> MaskingModule2DOutput:
        mask_ratio = self.mask_ratio
        structured_prob = self.structured_prob
        structured_indices = self.structured_masking_indices(source.shape[0], source.device)

        # True means masked for this object. So start with no mask and add masks by algorithm.
        # Exclude the channel dim for full mask.
        full_mask = torch.zeros_like(source[:, 0], dtype=torch.bool)
        mask_count = int(mask_ratio * full_mask.shape[1] * full_mask.shape[2])

        random_masking_indices = structured_indices.logical_not()
        if random_masking_indices.any():
            attn_mask, doc_ln = self.parse_indices(attention_mask, document_lengths, random_masking_indices)
            full_mask[random_masking_indices] = self.random_masking(
                full_mask[random_masking_indices], attn_mask, doc_ln, mask_count
            )

        if structured_indices.any():
            attn_mask, doc_ln = self.parse_indices(attention_mask, document_lengths, structured_indices)
            full_mask[structured_indices] = self.structured_masking(
                full_mask[structured_indices], attn_mask, doc_ln, mask_count
            )

        self._update_curriculum(mask_ratio)

        masking_metrics = MaskingMetrics(
            mask_ratio=mask_ratio,
            struct_mask_rate=structured_prob,
        )

        return MaskingModule2DOutput(
            pretrain_mask=full_mask,
            masking_metrics=masking_metrics,
            structured_masking_indices=structured_indices,
        )


class MultimodalPatchEmbedding(Module):
    def __init__(
        self,
        cfg: VitEncoderConfig,
        device: t_device = t_device("cpu"),
        dtype: t_dtype = torch.float32,
        current_step: int = 0,
        pretraining: bool = False,
    ):
        factory_kwargs = FactoryKwargs(device=device, dtype=dtype)
        super().__init__()

        self.config = cfg
        self.input_types = cfg.supported_modalities
        # TODO: Add tokens for modalities.

        self.padding_threshold = cfg.padding_threshold
        self.patch_freq_dim = cfg.patch_output_size[1]

        if "audio" in self.input_types:
            self.audio_patch_embedding = weight_norm(
                Conv2d(
                    1,
                    cfg.audio_output_channels,
                    kernel_size=cfg.input_patch_size,
                    stride=cfg.input_stride_size,
                    **factory_kwargs,
                )
            )
            if cfg.audio_output_channels != cfg.embedding_dim:
                normalization = self.config.get_normalization_module(cfg.audio_output_channels, **factory_kwargs)
                audio_upsampler = Linear(cfg.audio_output_channels, cfg.embedding_dim, **factory_kwargs)
                self.audio_upsampler: Module = Sequential(normalization, audio_upsampler)

            else:
                self.audio_upsampler = Identity()

            self.audio_mask_conversion = AvgPool1d(cfg.input_patch_size[0], cfg.input_stride_size[0])

            self.audio_pretrain_masking = MaskingModule2D(cfg, current_step=current_step) if pretraining else None

        if "image" in self.input_types:
            self.image_patch_embedding = weight_norm(
                Conv2d(
                    cfg.image_channels,
                    cfg.image_output_channels,
                    kernel_size=cfg.input_patch_size,
                    stride=cfg.input_stride_size,
                    **factory_kwargs,
                )
            )

            if cfg.image_output_channels != cfg.embedding_dim:
                normalization = self.config.get_normalization_module(cfg.image_output_channels, **factory_kwargs)
                image_upsampler = Linear(cfg.image_output_channels, cfg.embedding_dim, **factory_kwargs)
                self.image_upsampler: Module = Sequential(normalization, image_upsampler)

            else:
                self.image_upsampler = Identity()

            self.image_mask_conversion = AvgPool2d(cfg.input_patch_size, cfg.input_stride_size)

            self.image_pretrain_masking = MaskingModule2D(cfg, current_step=current_step) if pretraining else None

        if "text" in self.input_types:
            self.text_handler = Embedding(cfg.num_text_tokens, cfg.embedding_dim)

        if "video" in self.input_types:
            video_kernel = (cfg.video_tubelet_size,) + cfg.input_patch_size
            video_stride = (cfg.video_tubelet_size,) + cfg.input_stride_size

            self.video_patch_embedding = weight_norm(
                Conv3d(
                    cfg.video_channels,
                    cfg.video_output_channels,
                    kernel_size=video_kernel,
                    stride=video_stride,
                    bias=False,
                    **factory_kwargs,
                )
            )

            if cfg.video_output_channels != cfg.embedding_dim:
                normalization = self.config.get_normalization_module(cfg.video_output_channels, **factory_kwargs)
                video_upsampler = Linear(cfg.video_output_channels, cfg.embedding_dim, **factory_kwargs)
                self.video_upsampler: Module = Sequential(normalization, video_upsampler)
            else:
                self.video_upsampler = Identity()

            self.video_mask_conversion = AvgPool3d(video_kernel, video_stride)

    def padding(self, attention_mask: Tensor, masking_module: Module) -> Tensor:
        # Method to handle converting the attention mask after the patch embedding.
        attention_mask = masking_module(attention_mask.float())
        return torch.ge(attention_mask, self.padding_threshold)

    def compile(self, **kwargs):
        for k in (
            "audio_patch_embedding",
            "audio_upsampler",
            "audio_mask_conversion",
            "image_patch_embedding",
            "image_upsampler",
            "image_mask_conversion",
            "text_handler",
            "video_patch_embedding",
            "video_upsampler",
            "video_mask_conversion",
        ):
            if hasattr(self, k):
                setattr(self, k, torch.compile(getattr(self, k), **kwargs))

    @property
    def empty_masking_metrics(self) -> MaskingMetrics:
        return MaskingMetrics(
            mask_ratio=0.0,
            struct_mask_rate=0.0,
        )

    @property
    def empty_masking_outputs(self) -> MaskingModule2DOutput:
        return MaskingModule2DOutput(
            pretrain_mask=None,
            masking_metrics=self.empty_masking_metrics,
            structured_masking_indices=None,
        )

    @cached_property
    def kernel_seq_dim(self):
        return self.config.input_patch_size[0]

    def create_sub_document_ids(self, document_lengths: NestedTensor, pretrain_mask: Tensor) -> NestedTensor:
        sub_doc_lengths = []
        unmasked = pretrain_mask.flatten(start_dim=1).logical_not()

        for idx, (x, um) in enumerate(zip(document_lengths, unmasked)):
            if len(x) == 1:
                sub_doc_lengths.append(um[:x].sum().unsqueeze(0))
            else:
                sub_dl = []
                current_pos = 0
                for d in x:
                    sub_dl.append(um[current_pos : current_pos + d].sum())
                    current_pos += d
                sub_doc_lengths.append(torch.stack(sub_dl))

        sub_document_lengths = (
            torch.nested.nested_tensor(sub_doc_lengths, layout=torch.jagged) if sub_doc_lengths else None
        )
        assert isinstance(sub_document_lengths, NestedTensor)

        return sub_document_lengths

    def forward(
        self, inputs: Tensor, attention_mask: Optional[Tensor] = None, document_lengths: Optional[NestedTensor] = None
    ) -> PatchEmbeddingOutput:
        dimension = inputs.dim()
        sub_doc_lengths: Optional[NestedTensor] = None

        # Assume Text: (B, integer_tokens)
        if dimension == 2:
            output_tensor = self.text_handler(inputs)
            # TODO
            masking_outputs = self.empty_masking_outputs

        # Assume Audio: (B, T, F)
        if dimension == 3:
            output_tensor = self.audio_patch_embedding(inputs.unsqueeze(1))

            # Adjust the parameters to their convolved lengths.
            if attention_mask is not None:
                attention_mask = self.padding(attention_mask, self.audio_mask_conversion)
                attention_mask = attention_mask.unsqueeze(-1).repeat(1, 1, self.patch_freq_dim)

            if document_lengths is not None:
                document_lengths = (document_lengths / self.kernel_seq_dim).int() * self.patch_freq_dim

            if self.audio_pretrain_masking is None:
                masking_outputs = self.empty_masking_outputs
            else:
                masking_outputs = self.audio_pretrain_masking(output_tensor, attention_mask, document_lengths)

            if document_lengths is not None and masking_outputs.pretrain_mask is not None:
                sub_doc_lengths = self.create_sub_document_ids(document_lengths, masking_outputs.pretrain_mask)

            output_tensor = self.audio_upsampler(output_tensor.flatten(start_dim=2).transpose(1, 2))

        # Assume Image: (B, C, H, W)
        elif dimension == 4:
            # TODO: I don't think images need sample packing, but may be wrong.
            output_tensor = self.image_patch_embedding(inputs)

            if attention_mask is not None:
                attention_mask = self.padding(attention_mask, self.image_mask_conversion)

            if self.image_pretrain_masking is None:
                masking_outputs = self.empty_masking_outputs
            else:
                masking_outputs = self.image_pretrain_masking(output_tensor, attention_mask)

            # TODO: handle image document_ids
            output_tensor = self.image_upsampler(output_tensor.flatten(start_dim=2).transpose(1, 2))

        # Assume Video: (B, C, T, H, W)
        elif dimension == 5:
            output_tensor = self.video_patch_embedding(inputs)
            output_tensor = output_tensor.flatten(start_dim=2).transpose(1, 2)

            if attention_mask is not None:
                attention_mask = self.padding(attention_mask, self.video_mask_conversion)
                attention_mask = attention_mask.flatten(start_dim=1)

            # TODO: Create 3D analog, video doc_ids
            masking_outputs = self.empty_masking_outputs

        else:
            raise ValueError(
                f"Only support tensors of dim 2 (text), dim 3 (audio), 4 (images), or 5 (video). Got {dimension}"
            )

        if masking_outputs.pretrain_mask is not None:
            masking_outputs.pretrain_mask = masking_outputs.pretrain_mask.flatten(start_dim=1)

        if attention_mask is not None:
            attention_mask = attention_mask.flatten(start_dim=1)

        return PatchEmbeddingOutput(
            patches=output_tensor,
            attention_mask=attention_mask,
            document_lengths=document_lengths,
            sub_document_lengths=sub_doc_lengths,
            masking_data=masking_outputs,
        )
