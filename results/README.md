# Results

Raw outputs of the five notebooks of the published runs (four NVIDIA GeForce GTX 1070, PyTorch 2.14.1), and the
analysis derived from them. Every folder is written by one notebook; times are in milliseconds unless the column name
says otherwise.

| Folder | Notebook | Contents |
|---|---|---|
| `pilot/` | 01 | `env.json` (software and hardware), `topology.txt` (`nvidia-smi topo -m`), `bn_summary.csv` and `bn_layers_*.csv` (BN layers, collectives and payload per backbone), `memory.csv` (memory probe), `gradcheck.json`, `counts.csv`/`counts.json` (collective counts), `noise.json`/`noise_steps.csv` (timing noise), `speed.csv`/`speed.json` (cost projection), `decisions.json` (output stride, H2b threshold) |
| `microbench/` | 02 | `microbench.csv` (single-collective timings), `alpha_beta.csv` (fitted α and β per collective and GPU count), `predicted_collective_time.csv` (model prediction per backbone, GPU count and k) |
| `timing/` | 03 | one JSON per process (`<backbone>_w<GPUs>_k<k>_r<repeat>.json`) , process logs in `logs/`, `timing_summary.csv`, and `timing_runs.csv`, one row per process with update times, Δ, Δcomm, G, R, T^coll and the exposure ratio |
| `train/` | 04 | per run `<backbone>_<strategy>_s<seed>/log.json` (configuration, losses, evaluations, final and per-class IoU) and `train.log`; `training_runs.csv` (one row per run) and `training_curves.csv` (subset mIoU at every evaluation) |
| `analysis/` | 05 | tables of the hypothesis tests (`h1_*`, `h2a_*`, `h2b_*`, `h3_*`), overhead (`rq2_overhead.csv`), time to target (`rq3_*`), per-class IoU (`per_class_*`), Pareto front (`pareto.csv`), figures (`fig_*.png`), and `hypotheses.json` |

Model checkpoints were deleted at the end of every run and are not available.
