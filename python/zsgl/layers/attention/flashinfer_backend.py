"""Paged attention with FlashInfer kernels (upstream ``srt/layers/attention/flashinfer_backend.py``).

One kernel call per layer serves the whole batch, for prefill (EXTEND) and decode. The kernel
reads K/V directly from the pool through a page table, so nothing is padded or copied.

``init_forward_metadata`` builds the page table and plans once per batch; every layer then only
runs. FlashInfer's page table is ``(indices, indptr, last_page_len)``: request ``i`` owns pages
``indices[indptr[i]:indptr[i + 1]]``. Our slot ids are page ids times ``page_size`` plus the
offset in the page (S5 contract), so page ``p`` of a request is the slot at position
``p * page_size`` divided by ``page_size``.

bf16 / fp16 only: FlashInfer has no fp32 kernels. Kernels are compiled on first use (about 10 s
each) and cached on disk.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import torch

from zsgl.layers.attention.base_attn_backend import AttentionBackend
from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend

if TYPE_CHECKING:
    from zsgl.layers.radix_attention import RadixAttention
    from zsgl.model_executor.forward_batch_info import ForwardBatch

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
WORKSPACE_BYTES = 128 * 1024 * 1024  # FlashInfer's recommended size


def build_page_table(fb: ForwardBatch, page_size: int):
    """``(indices, indptr, last_page_len)`` of every request's first ``seq_len`` tokens, int32.
    ``indices`` is on the pool's device; the other two are on the CPU, where ``plan`` reads them."""
    seq_lens = torch.tensor(fb.seq_lens_cpu, dtype=torch.int64)
    num_pages = (seq_lens + page_size - 1) // page_size
    indptr = torch.zeros(len(seq_lens) + 1, dtype=torch.int32)
    indptr[1:] = num_pages.cumsum(0)
    last_page_len = (seq_lens - (num_pages - 1) * page_size).int()

    table = fb.req_to_token_pool.req_to_token
    most = int(num_pages.max())
    first_slots = table[fb.req_pool_indices, : most * page_size : page_size]  # [bs, most]
    used = torch.arange(most)[None] < num_pages[:, None]
    indices = (first_slots[used.to(table.device)] // page_size).int()
    return indices, indptr, last_page_len


class FlashInferAttnBackend(AttentionBackend):
    def __init__(self, model_runner) -> None:
        c = model_runner.model_config
        if c.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"the flashinfer backend needs bfloat16 or float16, got {c.dtype}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # deprecation noise from cutlass
            from flashinfer import (
                BatchDecodeWithPagedKVCacheWrapper,
                BatchPrefillWithPagedKVCacheWrapper,
            )

        self.num_heads = c.num_attention_heads
        self.num_kv_heads = c.num_key_value_heads
        self.head_dim = c.head_dim
        self.dtype = c.dtype
        self.page_size = model_runner.page_size
        # Allocated before the KV pool is sized, so memory profiling accounts for it.
        workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=model_runner.device)
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")
        self.decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "NHD",
            use_tensor_cores=self.num_heads // self.num_kv_heads >= 4,  # as in mini-sglang
        )
        self._no_cache = TorchNativeAttnBackend()

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        fb = forward_batch
        if fb.token_to_kv_pool is None:
            return
        indices, indptr, last_page_len = build_page_table(fb, self.page_size)
        kw = {"q_data_type": self.dtype, "kv_data_type": self.dtype}
        if fb.forward_mode.is_decode():
            self.decode_wrapper.plan(
                indptr,
                indices,
                last_page_len,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.page_size,
                **kw,
            )
        else:
            qo_indptr = torch.zeros(fb.batch_size + 1, dtype=torch.int32)
            qo_indptr[1:] = torch.tensor(fb.extend_seq_lens_cpu).cumsum(0)
            # causal: queries are the last tokens of the sequence, so a cached prefix is visible
            self.prefill_wrapper.plan(
                qo_indptr,
                indptr,
                indices,
                last_page_len,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.page_size,
                causal=True,
                **kw,
            )

    def _run(self, wrapper, q, k, v, layer: RadixAttention, fb: ForwardBatch, save_kv_cache: bool):
        n = q.shape[0]
        q = q.view(n, layer.tp_q_head_num, layer.head_dim)
        pool = fb.token_to_kv_pool
        if save_kv_cache:
            k = k.view(n, layer.tp_k_head_num, layer.head_dim)
            v = v.view(n, layer.tp_v_head_num, layer.head_dim)
            pool.set_kv_buffer(layer, fb.out_cache_loc, k, v)
        paged = (-1, self.page_size, layer.tp_k_head_num, layer.head_dim)
        kv = (
            pool.get_key_buffer(layer.layer_id).view(paged),
            pool.get_value_buffer(layer.layer_id).view(paged),
        )
        return wrapper.run(q.contiguous(), kv).view(n, -1)

    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        if forward_batch.token_to_kv_pool is None:  # naive engine: nothing is paged
            return self._no_cache.forward_extend(q, k, v, layer, forward_batch, save_kv_cache)
        return self._run(self.prefill_wrapper, q, k, v, layer, forward_batch, save_kv_cache)

    def forward_decode(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        return self._run(self.decode_wrapper, q, k, v, layer, forward_batch, save_kv_cache)
