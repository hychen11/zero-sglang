# Owner red tests: radix cache (S7a), memory pools (S5), glue (S7b)

See `OWNER_GUIDE.md` at the repo root for the full list of owner red tests (S4/S5/S6/S7a/S7b)
and the order to implement them in. This file covers the radix suite.

## Radix cache (Stage 7a)

`test_radix_cache.py` specifies the owner's `python/zsgl/mem_cache/radix_cache.py`.
The tests are written first and stay red until the tree is implemented, so they are
skipped by default. Run them with:

```bash
pytest -q tests/mem_cache --run-radix          # or: ZSGL_RUN_RADIX=1 pytest -q tests/mem_cache
pytest -q tests/mem_cache --run-radix -k split # one group at a time
```

Suggested order: `radix_key` / `child_key` -> `insert_then_match` / `split` /
`branching` -> sizes and locks -> eviction -> `page_*` -> `checkpoint_*` -> `fuzz_*`.

- `fake_allocator.py` is a strict allocator: double frees and frees of unknown indices
  fail immediately, so leaks show up as test failures.
- `check_invariants()` in the test file is the list of tree invariants (page alignment,
  disjoint KV indices, lock monotonicity, size accounting).
- The suite was validated against a throwaway reference implementation (not committed)
  and with mutations (unlocked eviction, missing split, missing duplicate free, wrong
  lock accounting), each of which fails several tests.

Rules: agents own these tests and must not implement `radix_cache.py`. If a test turns
out to be wrong, fix the test (and say so in the PR); if the tree has a bug, add a
failing test and leave the fix to the owner. When a stage is complete, remove its marker from
`OWNER_MARKERS` in `tests/conftest.py` so its tests join the default run and CI.
