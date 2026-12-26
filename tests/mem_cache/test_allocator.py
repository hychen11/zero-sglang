"""S5 red tests: KV slot allocators (owner: python/zsgl/mem_cache/allocator.py).

Run: ``pytest -q tests/mem_cache/test_allocator.py --run-kv``

Ported in spirit from mini-sglang ``tests/core/test_cache_allocate.py`` and upstream's paged
allocator semantics (``alloc_extend`` / ``alloc_decode`` keep position j at in-page offset
j % page_size).
"""

from __future__ import annotations

import random

import pytest
import torch

from zsgl.mem_cache.allocator import PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator
from zsgl.mem_cache.base_prefix_cache import AllocatorLike

pytestmark = pytest.mark.kv


def _t(x):
    return torch.tensor(x, dtype=torch.int64)


# ----------------------------------------------------------------------------- page_size == 1


def test_token_allocator_basics():
    a = TokenToKVPoolAllocator(size=10)
    assert isinstance(a, AllocatorLike) and a.page_size == 1 and a.size == 10
    assert a.available_size() == 10
    x = a.alloc(4)
    assert x.dtype == torch.int64 and x.dim() == 1 and len(x) == 4
    assert len(set(x.tolist())) == 4
    assert all(1 <= s <= 10 for s in x.tolist()), "slot 0 is reserved"
    assert a.available_size() == 6


def test_token_allocator_all_or_nothing_and_reuse():
    a = TokenToKVPoolAllocator(8)
    x = a.alloc(8)
    assert sorted(x.tolist()) == list(range(1, 9))
    assert a.alloc(1) is None
    a.free(x[:3])
    assert a.available_size() == 3
    assert a.alloc(4) is None and a.available_size() == 3
    y = a.alloc(3)
    assert sorted(y.tolist()) == sorted(x[:3].tolist())
    a.free(torch.empty(0, dtype=torch.int64))
    assert a.available_size() == 0
    a.clear()
    assert a.available_size() == 8


def test_token_allocator_random_never_double_hands_out():
    rng = random.Random(0)
    a = TokenToKVPoolAllocator(64)
    held: list[torch.Tensor] = []
    for _ in range(500):
        if held and rng.random() < 0.45:
            a.free(held.pop(rng.randrange(len(held))))
        else:
            got = a.alloc(rng.randint(1, 9))
            if got is not None:
                held.append(got)
        live = torch.cat(held).tolist() if held else []
        assert len(live) == len(set(live))
        assert a.available_size() + len(live) == 64


# ----------------------------------------------------------------------------- paged


@pytest.mark.parametrize("page_size", [2, 4, 16])
def test_paged_alloc_whole_pages(page_size):
    a = PagedTokenToKVPoolAllocator(size=8 * page_size, page_size=page_size)
    assert isinstance(a, AllocatorLike)
    assert a.num_pages == 8 and a.available_size() == 8 * page_size
    x = a.alloc(3 * page_size)
    assert len(x) == 3 * page_size
    pages = x.view(3, page_size)
    for p in pages:
        assert p[0] % page_size == 0 and p[0] >= page_size, "page 0 is reserved"
        assert torch.equal(p, torch.arange(p[0], p[0] + page_size)), "a page's slots are contiguous"
    assert len(set((x // page_size).tolist())) == 3
    assert a.available_size() == 5 * page_size


def test_paged_alloc_all_or_nothing_and_free_by_page():
    a = PagedTokenToKVPoolAllocator(16, 4)
    x = a.alloc(16)
    assert a.alloc(4) is None
    a.free(x[4:5])  # one index frees its whole page
    assert a.available_size() == 4
    y = a.alloc(4)
    assert torch.equal(y, x[4:8])
    a.free(x)
    assert a.available_size() == 16
    a.clear()
    assert a.available_size() == 16


def _check_extend(out, prefix_lens, seq_lens, last_loc, page_size):
    """Every new position j sits at offset j % page_size, continues the prefix's page, and
    slots are unique."""
    pos = 0
    for p, s, last in zip(prefix_lens, seq_lens, last_loc, strict=True):
        slots = out[pos : pos + (s - p)].tolist()
        pos += s - p
        prev = last
        for j, slot in zip(range(p, s), slots, strict=True):
            assert slot % page_size == j % page_size, (j, slot)
            assert slot >= page_size, "page 0 is reserved"
            if j % page_size != 0:
                assert slot == prev + 1, "within a page positions are consecutive slots"
            prev = slot
    assert len(set(out.tolist())) == len(out)


@pytest.mark.parametrize("page_size", [1, 4])
def test_paged_alloc_extend_fresh_requests(page_size):
    a = PagedTokenToKVPoolAllocator(64, page_size)
    prefix, seq, last = [0, 0], [5, 9], [-1, -1]
    out = a.alloc_extend(_t(prefix), _t(seq), _t(last), 14)
    assert out is not None and len(out) == 14
    _check_extend(out, prefix, seq, last, page_size)
    pages_used = sum(-(-s // page_size) for s in seq)
    assert a.available_size() == 64 - pages_used * page_size


def test_paged_alloc_extend_continues_partial_page():
    ps = 4
    a = PagedTokenToKVPoolAllocator(64, ps)
    first = a.alloc_extend(_t([0]), _t([6]), _t([-1]), 6)  # pages A (0..3), B (4..5 used)
    free_before = a.available_size()
    out = a.alloc_extend(_t([6]), _t([11]), _t([first[-1].item()]), 5)
    _check_extend(out, [6], [11], [first[-1].item()], ps)
    assert out[0].item() == first[-1].item() + 1, "fills the rest of the prefix's last page"
    assert out[1].item() == first[-1].item() + 2
    assert free_before - a.available_size() == ps, "positions 8..10 need exactly one new page"


def test_paged_alloc_extend_prefix_on_page_boundary_takes_new_page():
    ps = 4
    a = PagedTokenToKVPoolAllocator(64, ps)
    first = a.alloc_extend(_t([0]), _t([8]), _t([-1]), 8)
    out = a.alloc_extend(_t([8]), _t([10]), _t([first[-1].item()]), 2)
    _check_extend(out, [8], [10], [first[-1].item()], ps)
    assert out[0].item() // ps not in set((first // ps).tolist())


def test_paged_alloc_extend_all_or_nothing():
    a = PagedTokenToKVPoolAllocator(8, 4)
    assert a.alloc_extend(_t([0, 0]), _t([5, 4]), _t([-1, -1]), 9) is None
    assert a.available_size() == 8


def test_paged_alloc_decode():
    ps = 4
    a = PagedTokenToKVPoolAllocator(64, ps)
    first = a.alloc_extend(_t([0, 0]), _t([3, 4]), _t([-1, -1]), 7)
    last = [first[2].item(), first[6].item()]
    free_before = a.available_size()
    # req0 position 3 stays on its page; req1 position 4 needs a new page
    out = a.alloc_decode(_t([4, 5]), _t(last))
    assert out[0].item() == last[0] + 1
    assert out[1].item() % ps == 0 and out[1].item() // ps != last[1] // ps
    assert free_before - a.available_size() == ps


def test_paged_alloc_decode_all_or_nothing():
    a = PagedTokenToKVPoolAllocator(8, 4)
    x = a.alloc_extend(_t([0, 0]), _t([4, 4]), _t([-1, -1]), 8)
    assert a.alloc_decode(_t([5, 5]), _t([x[3].item(), x[7].item()])) is None
    assert a.available_size() == 0


def test_paged_alloc_decode_partial_shortage_takes_nothing():
    """Two new pages needed, one free: the shortage check must compare pages, not slots."""
    a = PagedTokenToKVPoolAllocator(12, 4)
    x = a.alloc(8)
    last = _t([x[3].item(), x[7].item()])
    assert a.alloc_decode(_t([5, 5]), last) is None
    assert a.available_size() == 4
    assert last.tolist() == [x[3].item(), x[7].item()], "last_loc is the caller's"


@pytest.mark.parametrize("page_size", [1, 2, 8])
def test_paged_random_requests_never_share_pages(page_size):
    """Grow random requests by extend/decode and finish them; pages are never shared and the
    free count is always exact."""
    rng = random.Random(page_size)
    a = PagedTokenToKVPoolAllocator(32 * page_size, page_size)
    reqs: dict[int, list[int]] = {}
    for step in range(400):
        op = rng.random()
        if reqs and op < 0.25:
            rid = rng.choice(list(reqs))
            a.free(_t(reqs.pop(rid)))
        elif reqs and op < 0.6:
            rid = rng.choice(list(reqs))
            slots = reqs[rid]
            out = a.alloc_decode(_t([len(slots) + 1]), _t([slots[-1]]))
            if out is not None:
                assert out[0].item() % page_size == len(slots) % page_size
                slots.append(out[0].item())
        else:
            n = rng.randint(1, 3 * page_size)
            out = a.alloc_extend(_t([0]), _t([n]), _t([-1]), n)
            if out is not None:
                reqs[step] = out.tolist()
        owners: dict[int, int] = {}
        for rid, slots in reqs.items():
            for s in slots:
                assert owners.setdefault(s // page_size, rid) == rid, "page shared by two requests"
        assert a.available_size() == (32 - len(owners)) * page_size
