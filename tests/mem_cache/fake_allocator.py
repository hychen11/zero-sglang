"""A strict in-memory KV-slot allocator for prefix-cache tests.

Satisfies ``zsgl.mem_cache.base_prefix_cache.AllocatorLike``. Any double free, or
free of an index that was never handed out, fails immediately, so leaks and
double frees in the radix tree show up as test failures.
"""

from __future__ import annotations

import torch


class FakeAllocator:
    def __init__(self, size: int = 1024, page_size: int = 1) -> None:
        self.size = size
        self.page_size = page_size
        self._free: list[int] = list(range(size))
        self._allocated: set[int] = set()
        self.freed_log: list[list[int]] = []  # one entry per free() call

    def alloc(self, n: int) -> torch.Tensor:
        assert n <= len(self._free), f"FakeAllocator out of slots: need {n}, have {len(self._free)}"
        out, self._free = self._free[:n], self._free[n:]
        self._allocated.update(out)
        return torch.tensor(out, dtype=torch.int64)

    def free(self, free_index: torch.Tensor) -> None:
        idx = [int(i) for i in free_index.tolist()]
        assert len(set(idx)) == len(idx), f"duplicate indices in one free: {idx}"
        for i in idx:
            assert i in self._allocated, f"free of index {i} that is not allocated (double free?)"
        self._allocated.difference_update(idx)
        self._free.extend(idx)
        self.freed_log.append(idx)

    def num_free(self) -> int:
        return len(self._free)

    def allocated(self) -> set[int]:
        return set(self._allocated)

    def all_freed(self) -> list[int]:
        return [i for chunk in self.freed_log for i in chunk]
