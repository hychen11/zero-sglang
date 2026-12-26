"""KV slot allocators (S5) -- 👤 OWNER-WRITTEN. Agents must not implement the bodies.

Upstream: ``sglang/srt/mem_cache/allocator/token.py::TokenToKVPoolAllocator`` and
``allocator/paged.py::PagedTokenToKVPoolAllocator``.

Red tests: ``tests/mem_cache/test_allocator.py`` (``pytest --run-kv``). Both classes must
also satisfy ``base_prefix_cache.AllocatorLike`` (``page_size`` + ``free``), so the radix
tree can hand evicted slots back.

Contracts:

* Slot ids handed out are in ``1 .. size + page_size - 1``; slot 0 / page 0 is reserved
  (padding), never returned. ``size`` is the number of usable token slots
  (for the paged allocator ``num_pages = size // page_size`` usable pages, ids ``1..num_pages``).
* Every ``alloc*`` is all-or-nothing: on shortage it returns ``None`` and takes nothing.
* Returned tensors are 1-D ``torch.int64`` on ``device``.
* ``available_size()`` counts free **token slots** (free pages * page_size when paged).
* Paged: a page belongs to one owner at a time; ``free(indices)`` releases every page that
  any index in ``indices`` falls on (``unique(indices // page_size)``), so callers free whole
  pages' worth of indices. ``free`` of an empty tensor is a no-op.
"""

from __future__ import annotations

import torch


class BaseTokenToKVPoolAllocator:
    """Interface only: subclasses override every method."""

    page_size: int
    size: int

    def available_size(self) -> int:
        raise NotImplementedError

    def alloc(self, need_size: int) -> torch.Tensor | None:
        raise NotImplementedError

    def free(self, free_index: torch.Tensor) -> None:
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    def get_kvcache(self):
        """The ``MHATokenToKVPool`` this allocator hands out slots of (may be ``None`` in tests)."""
        raise NotImplementedError


class TokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Token-granular free list (page_size == 1)."""

    def __init__(self, size: int, device: str | torch.device = "cpu", kvcache=None) -> None:
        """Attributes: ``size``, ``page_size`` (= 1), ``device``. All slots ``1..size`` free."""
        self.size = size
        self.page_size = 1
        self.device = device
        self.kvcache = kvcache
        self.free_slots = torch.arange(
            self.page_size, self.page_size + self.size, dtype=torch.int64, device=self.device
        )

    def available_size(self) -> int:
        return len(self.free_slots)

    def alloc(self, need_size: int) -> torch.Tensor | None:
        """``need_size`` free slots (any order), or ``None``."""
        if self.available_size() >= need_size:
            res = self.free_slots[:need_size]
            self.free_slots = self.free_slots[need_size:]
            return res
        return None

    def free(self, free_index: torch.Tensor) -> None:
        self.free_slots = torch.cat([self.free_slots, free_index])

    def clear(self) -> None:
        self.free_slots = torch.arange(
            self.page_size, self.page_size + self.size, dtype=torch.int64, device=self.device
        )

    def get_kvcache(self):
        return self.kvcache


class PagedTokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Page-granular allocator: slots of one page are contiguous ``[p*page_size, (p+1)*page_size)``."""

    def __init__(
        self, size: int, page_size: int, device: str | torch.device = "cpu", kvcache=None
    ) -> None:
        """Attributes: ``size``, ``page_size``, ``num_pages`` (= size // page_size), ``device``."""
        self.size = size
        self.page_size = page_size
        self.num_pages = size // page_size
        self.device = device
        self.kvcache = kvcache
        self.free_slots = torch.arange(1, self.num_pages + 1, dtype=torch.int64, device=self.device)

    def available_size(self) -> int:
        return len(self.free_slots) * self.page_size

    def alloc(self, need_size: int) -> torch.Tensor | None:
        """Whole pages: ``need_size`` must be a multiple of ``page_size``; returns the slots of
        ``need_size // page_size`` pages, each page's slots contiguous and in order."""
        assert need_size % self.page_size == 0
        if self.available_size() >= need_size:
            need_page = need_size // self.page_size
            res = self.free_slots[:need_page]
            self.free_slots = self.free_slots[need_page:]
            offsets = torch.arange(self.page_size, dtype=torch.int64, device=self.device)
            return (res[:, None] * self.page_size + offsets).reshape(-1)
        return None

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ) -> torch.Tensor | None:
        """Slots for positions ``prefix_lens[i] .. seq_lens[i]-1`` of every request, concatenated
        in request order (length ``extend_num_tokens == sum(seq_lens - prefix_lens)``).

        ``last_loc[i]`` is the slot of position ``prefix_lens[i]-1`` (``-1`` if the prefix is
        empty). Position ``j`` must land at in-page offset ``j % page_size``: first fill the rest
        of the page ``last_loc[i]`` is on (``last_loc+1, last_loc+2, ...``), then take new pages.
        """
        pages = (seq_lens - 1 + self.page_size) // self.page_size - (
            prefix_lens - 1 + self.page_size
        ) // self.page_size
        if int(pages.sum()) > len(self.free_slots):
            return None
        out = []
        for prefix, seq, last, n in zip(
            prefix_lens.tolist(), seq_lens.tolist(), last_loc.tolist(), pages.tolist(), strict=True
        ):
            need = seq - prefix
            fill = min(need, -prefix % self.page_size)
            out.append(
                torch.arange(last + 1, last + 1 + fill, dtype=torch.int64, device=self.device)
            )
            out.append(self.alloc(n * self.page_size)[: need - fill])
        out = torch.cat(out)
        assert len(out) == extend_num_tokens
        return out

    def alloc_decode(self, seq_lens: torch.Tensor, last_loc: torch.Tensor) -> torch.Tensor | None:
        """One slot per request for position ``seq_lens[i]-1`` (``seq_lens`` already include the
        new token): ``last_loc[i] + 1`` if that stays on the same page, else a fresh page's first slot."""
        new_page = (seq_lens - 1) % self.page_size == 0
        if int(new_page.sum()) > len(self.free_slots):
            return None
        out = last_loc.clone()
        for i in range(len(seq_lens)):
            if new_page[i]:
                out[i] = self.alloc(self.page_size)[0]
            else:
                out[i] += 1
        return out

    def free(self, free_index: torch.Tensor) -> None:
        pages = torch.unique(free_index // self.page_size)
        self.free_slots = torch.cat([self.free_slots, pages])

    def clear(self) -> None:
        self.free_slots = torch.arange(1, self.num_pages + 1, dtype=torch.int64, device=self.device)

    def get_kvcache(self):
        return self.kvcache
