import pytest
import torch

from tests.mem_cache.fake_allocator import FakeAllocator
from zsgl.mem_cache.base_prefix_cache import AllocatorLike


def test_satisfies_allocator_protocol():
    assert isinstance(FakeAllocator(8), AllocatorLike)


def test_alloc_and_free_roundtrip():
    a = FakeAllocator(8)
    x = a.alloc(3)
    assert x.dtype == torch.int64 and x.tolist() == [0, 1, 2]
    assert a.num_free() == 5
    a.free(x[:2])
    assert a.num_free() == 7
    assert a.all_freed() == [0, 1]
    assert a.allocated() == {2}


def test_double_free_fails():
    a = FakeAllocator(8)
    x = a.alloc(2)
    a.free(x)
    with pytest.raises(AssertionError, match="not allocated"):
        a.free(x)


def test_free_of_never_allocated_fails():
    a = FakeAllocator(8)
    with pytest.raises(AssertionError):
        a.free(torch.tensor([5]))


def test_out_of_slots_fails():
    a = FakeAllocator(2)
    with pytest.raises(AssertionError, match="out of slots"):
        a.alloc(3)
