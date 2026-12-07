# Experiment scripts

`xN_<name>.py` / `.sh`, one per experiment in ROADMAP.md ("实验计划"). Each script must
re-run end to end with one command, put its parameters at the top (or in
`configs/xN.yaml`), write raw data under `benchmark/results/raw/xN/` and its report to
`benchmark/results/xN_<name>.md`.
