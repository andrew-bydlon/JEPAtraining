from dataclasses import field
from functools import partial
import logging
from typing import Optional

import torch
from torch import Tensor
from torch.nn.functional import pad
from torch.nn.attention.flex_attention import create_block_mask, BlockMask, and_masks, _mask_mod_signature

__all__ = ["mask_mod_generator"]

NestedTensor = torch.nested._internal.nested_tensor.NestedTensor
logger = logging.getLogger(__name__)


# Helper functions
def _create_padding_mask(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor, attention_mask: Tensor) -> Tensor:
    return attention_mask[b, kv_idx] & attention_mask[b, q_idx]


def _convert_doc_lengths_to_doc_ids(document_lengths: NestedTensor, seq_length: int) -> Tensor:
    device = document_lengths.device

    padded_document_length = document_lengths.to_padded_tensor(padding=0)
    padded_document_length = torch.cat(
        [padded_document_length, (seq_length - padded_document_length.sum(dim=-1).unsqueeze(-1))], dim=-1
    )
    padded_document_length = padded_document_length.flatten()

    idx = torch.arange(padded_document_length.shape[0], device=device, dtype=torch.int32)
    return torch.repeat_interleave(idx, padded_document_length).reshape(document_lengths.shape[0], -1)


def _create_doc_id_mask(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor, document_id: Tensor) -> Tensor:
    return document_id[b, q_idx] == document_id[b, kv_idx]


def _create_window_mask(
    b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor, window_size: int, org_idx: Optional[Tensor]
) -> Tensor:
    if org_idx is not None:
        q_idx = org_idx[b, q_idx]
        kv_idx = org_idx[b, kv_idx]

    return torch.abs(q_idx - kv_idx) <= window_size


def _create_block_mask(
    b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor, block_size: int, org_idx: Optional[Tensor]
) -> Tensor:
    if org_idx is not None:
        q_idx = org_idx[b, q_idx]
        kv_idx = org_idx[b, kv_idx]

    return (q_idx // block_size) == (kv_idx // block_size)


# Mask Mod Generators
def document_mask_mod(document_lengths: NestedTensor, seq_length: int) -> _mask_mod_signature:
    document_id = _convert_doc_lengths_to_doc_ids(document_lengths, seq_length=seq_length)
    return partial(_create_doc_id_mask, document_id=document_id)


def causal_mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
    return q_idx >= kv_idx


# Master function
@torch.no_grad()
def mask_mod_generator(
    batch_size: int,
    seq_length: int,
    window_size: int,
    block_size: int,
    attention_mask: Optional[Tensor] = None,
    document_lengths: Optional[NestedTensor] = None,
    input_pos: Optional[Tensor] = None,
    mask_mod_options: set[str] = field(default_factory=lambda: set()),
) -> Optional[BlockMask]:

    B = 1  # For some cases, e.g. causal, the block behaves identically for all batch elements, saving compute.
    # List append is not supported by compile? Tuple addition seems okay.
    mask_mods: tuple[_mask_mod_signature, ...] = tuple()

    # Use original positions to track attention indices.
    if input_pos is not None and any(x in mask_mod_options for x in ("window", "block")):
        org_idx = (
            torch.arange(0, input_pos.shape[1], device=input_pos.device, dtype=torch.int32)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        org_idx = org_idx[input_pos].reshape(batch_size, -1)
        # Handle sequence padding
        if org_idx.shape[1] != seq_length:
            org_idx = pad(org_idx, (0, seq_length - org_idx.shape[1]), value=-4096)
        B = batch_size
    else:
        org_idx = None

    if document_lengths is not None:
        mask_mods += (document_mask_mod(document_lengths, seq_length=seq_length),)
        B = batch_size

    if attention_mask is not None:
        mask_mods += (partial(_create_padding_mask, attention_mask=attention_mask),)
        B = batch_size

    for string in mask_mod_options:
        if string == "window":
            mask_mods += (partial(_create_window_mask, window_size=window_size, org_idx=org_idx),)
        elif string == "causal":
            mask_mods += (causal_mask_mod,)
        elif string == "block":
            mask_mods += (partial(_create_block_mask, block_size=block_size, org_idx=org_idx),)
        else:
            logger.info(f"Got mask type {string} which is not among (window, causal, block). Skipping!")

    if len(mask_mods) == 0:
        return None

    mask_mod = mask_mods[0] if len(mask_mods) == 1 else and_masks(*mask_mods)

    return create_block_mask(
        mask_mod=mask_mod,
        B=B,
        H=1,
        Q_LEN=seq_length,
        KV_LEN=seq_length,
    )
