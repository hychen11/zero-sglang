# Experiment results

Reports written by agents (see ROADMAP.md, "实验计划"). One row per report; raw data goes
to `raw/<experiment>/` (git-ignored) and each report states the exact command that
produced it.

| # | Report | Date | Commit | Summary |
|---|---|---|---|---|
| X1 | x1_radix_ablation.md | — | — | not run yet (needs S7b) |
| X2 | x2_eviction_pagesize.md | — | — | not run yet (needs S7b) |
| X3 | x3_e2e_compare.md | — | — | not run yet (needs S11) |
| X4 | [x4_attention_baseline.md](x4_attention_baseline.md) | 2026-12-30 | c50a392 + S7a | before S8: 594.7 output tok/s (256 seqs, 5090); per-request attention loop is ~81% of the time |
| X4 | [x4_chunked_prefill.md](x4_chunked_prefill.md) | 2027-01-01 | a22b6d9 | after S6: 578.4 output tok/s with chunking off (no visible regression); with torch_native, chunking shortens each prefill step but lowers throughput 44-57% |
| X4 | [x4_attention_backend.md](x4_attention_backend.md) | 2027-01-01 | S8 | FlashInfer: 5849.8 output tok/s (10.1x torch_native), same accuracy vs fp32; now bound by per-layer kernel launches from Python |
| X4 | [x4_cuda_graph.md](x4_cuda_graph.md) | 2027-01-01 | S9 | CUDA graph for decode: 7409.0 output tok/s (+27% over S8), decode step 1.7-3.2x faster; now bound by the GPU |
| X4 | x4_<feature>.md | — | — | one per Part B stage |
