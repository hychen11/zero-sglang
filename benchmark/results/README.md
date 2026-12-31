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
| X4 | x4_<feature>.md | — | — | one per Part B stage |
