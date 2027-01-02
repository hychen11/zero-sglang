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


def build_page_table(fb: ForwardBatch, page_size: int, num_padding: int = 0):
    """``(indices, indptr, last_page_len)`` of every request's first ``seq_len`` tokens, int32,
    followed by ``num_padding`` one-token requests in the reserved page 0.
    ``indices`` is on the pool's device; the other two are on the CPU, where ``plan`` reads them."""
    n = fb.batch_size if fb.req_pool_indices is not None else 0  # 0: only padding (capture)
    seq_lens = torch.tensor(fb.seq_lens_cpu[:n] + [1] * num_padding, dtype=torch.int64)
    num_pages = (seq_lens + page_size - 1) // page_size
    indptr = torch.zeros(len(seq_lens) + 1, dtype=torch.int32)
    indptr[1:] = num_pages.cumsum(0)
    last_page_len = (seq_lens - (num_pages - 1) * page_size).int()

    table = fb.req_to_token_pool.req_to_token
    padding = torch.zeros(num_padding, dtype=torch.int32, device=table.device)
    if n == 0:
        return padding, indptr, last_page_len
    num_pages = num_pages[:n]
    most = int(num_pages.max())
    first_slots = table[fb.req_pool_indices, : most * page_size : page_size]  # [bs, most]
    used = torch.arange(most)[None] < num_pages[:, None]
    indices = (first_slots[used.to(table.device)] // page_size).int()
    if num_padding:
        indices = torch.cat([indices, padding])
    return indices, indptr, last_page_len


class FlashInferAttnBackend(AttentionBackend):
    supports_cuda_graph = True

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
        self._workspace = workspace
        self._active_decode = self.decode_wrapper  # the wrapper planned for the current batch
        self._graph_wrappers: dict[int, BatchDecodeWithPagedKVCacheWrapper] = {}
        self._no_cache = TorchNativeAttnBackend()

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        fb = forward_batch
        if fb.token_to_kv_pool is None:
            return
        indices, indptr, last_page_len = build_page_table(fb, self.page_size)
        if fb.forward_mode.is_decode():
            self._plan_decode(self.decode_wrapper, indices, indptr, last_page_len)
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
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )

    def _plan_decode(self, wrapper, indices, indptr, last_page_len) -> None:
        wrapper.plan(
            indptr,
            indices,
            last_page_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.page_size,
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )
        self._active_decode = wrapper

    # ------------------------------------------------------------------ CUDA graph (S9)

    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        def buf(n: int) -> torch.Tensor:
            return torch.zeros(n, dtype=torch.int32, device=self._workspace.device)

        # Shared by the graphs of all batch sizes: only one is planned and replayed at a time.
        # Requests may share pages, so the pool size does not bound the number of indices.
        max_pages = -(-max_context_len // self.page_size)
        self._indices_buf = buf(max_bs * max_pages)
        self._indptr_buf, self._last_page_len_buf = buf(max_bs + 1), buf(max_bs)

    def init_graph_metadata(self, forward_batch: ForwardBatch, bs: int, num_padding: int) -> None:
        wrapper = self._graph_wrappers.get(bs)
        if wrapper is None:  # a graph-mode wrapper works for one batch size only
            wrapper = self._graph_wrappers[bs] = type(self.decode_wrapper)(
                self._workspace,
                "NHD",
                use_cuda_graph=True,
                use_tensor_cores=self.decode_wrapper.use_tensor_cores,
                paged_kv_indptr_buffer=self._indptr_buf[: bs + 1],
                paged_kv_indices_buffer=self._indices_buf,
                paged_kv_last_page_len_buffer=self._last_page_len_buf[:bs],
            )
        self._plan_decode(wrapper, *build_page_table(forward_batch, self.page_size, num_padding))

    # ------------------------------------------------------------------ forward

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
        return self._run(self._active_decode, q, k, v, layer, forward_batch, save_kv_cache)
