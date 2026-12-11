# Synchronized Batch Normalization Under Gradient Accumulation

**Accuracy and time against post-local SGD for DeepLabV3 on consumer GPUs**

This repository contains the notebooks, raw results, and analysis of a study that compares two ways of training
DeepLabV3 when GPU memory allows only two images per GPU:

* **SyncBN + accumulation** — synchronized batch normalization with gradient accumulation over two micro-batches,
  the first inside DDP's `no_sync`;
* **Post-local SGD** — 200 updates of DDP with per-GPU BN, then rounds of *H* = 2 local steps followed by one
  all-reduce of parameters and BN buffers.

Five ImageNet-pretrained backbones (ResNet-18, ResNet-50, ResNet-101, MobileNetV3-Large, EfficientNet-B0) are trained
on the 1,464 PASCAL VOC 2012 training images for 2,000 updates of 16 images, with three seeds, on four 8 GB
NVIDIA GeForce GTX 1070 GPUs. Timing runs on two and four GPUs split the overhead of SyncBN into communication and
computation, and collective micro-benchmarks test a latency–bandwidth (α–β) cost model.

## Research questions

| | Question | Hypotheses |
|---|---|---|
| RQ1 | Does SyncBN with accumulation reach a higher final mIoU than post-local SGD after 2,000 updates? | H1 |
| RQ2 | How much time does SyncBN add per update under `no_sync`, and can an α–β model predict its communication? | H2a, H2b |
| RQ3 | Which strategy reaches a target mIoU sooner, and does BN traffic per gradient byte change the answer? | H3 |

## Main results

| Finding | Value | Source |
|---|---|---|
| Final mIoU, SyncBN vs. post-local SGD | 0.60–0.72 vs. 0.44–0.58; +12.6 to +16.5 points for every backbone (H1 supported) | `results/analysis/h1_final_miou.csv`, `h1_paired_ci.csv` |
| Per-class IoU | SyncBN higher in all 21 classes for every backbone | `results/analysis/per_class_gap.csv` |
| Overhead of SyncBN, 4 GPUs, k = 2 | 7.9% to 12.7% of the update time | `results/analysis/rq2_overhead.csv` |
| Offset fraction ordered by BN collectives per gradient byte | not supported (H2a) | `results/analysis/h2a_offset_fraction.csv` |
| α–β model against in-situ collective time | MAPE 27% to 320% (H2b not supported) | `results/analysis/h2b_mape.csv` |
| Time to targets relative to the lower final mIoU | SyncBN in 18% to 49% of the time of post-local SGD; H3 not supported | `results/analysis/rq3_tta.csv`, `rq3_tta_grid.csv` |

Post-local SGD changes both normalization and synchronization, so the comparison does not attribute the accuracy gap
to either. The accuracies belong to a short, small-data regime and are below published DeepLabV3 results, which use the
10,582-image augmented set and long schedules.

## Repository structure

```
.
├── notebooks/
│   ├── 01_pilot.ipynb          # environment, BN counts, memory probe, gradient and collective checks, noise, cost
│   ├── 02_microbench.ipynb     # single-collective micro-benchmarks and α–β fit
│   ├── 03_timing.ipynb         # interleaved timing runs: SyncBN, local BN, matched and eager controls
│   ├── 04_train.ipynb          # 30 training runs (5 backbones × 2 strategies × 3 seeds)
│   └── 05_analysis.ipynb       # hypothesis tests, time to target, Pareto front, figures
├── results/
│   ├── pilot/                  # output of 01
│   ├── microbench/             # output of 02
│   ├── timing/                 # output of 03 (one JSON per process) and timing_runs.csv
│   ├── train/                  # output of 04 (log.json and train.log per run, training_runs.csv, training_curves.csv)
│   └── analysis/               # output of 05 (tables as CSV, figures as PNG, hypotheses.json)
├── data/                       # PASCAL VOC 2012 is placed here (not included; see data/README.md)
├── figures/diagrams/           # schematic figures of the paper
├── scripts/
│   ├── download_voc.sh         # downloads and verifies PASCAL VOC 2012
│   └── make_diagrams.py        # draws the schematic figures
├── paper/paper.pdf
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Environment

| Component | Version |
|---|---|
| GPUs | 4 × NVIDIA GeForce GTX 1070, 8 GB (Pascal, compute capability 6.1), PCIe |
| Python | 3.12 |
| PyTorch | 2.14.1 (CUDA 12.6 build) |
| NCCL | 2.29.3 |
| segmentation-models-pytorch | 0.6.0 |
| timm | 1.0.31 |

All runs use 32-bit floating point. PyTorch 2.15 and later no longer publish CUDA 12.6 packages with Pascal support, so
reproducing the timing on Pascal GPUs requires PyTorch 2.14. The full environment of the runs is recorded in
`results/pilot/env.json`.

## Reproducing the study

The notebooks read and write paths relative to the repository root (`results/`, `data/`), so they are executed with
the repository root as working directory, here with papermill:

```bash
pip install -r requirements.txt
bash scripts/download_voc.sh            # about 2 GB, into data/
for nb in 01_pilot 02_microbench 03_timing 04_train 05_analysis; do
  papermill notebooks/$nb.ipynb notebooks/$nb.ipynb --cwd .
done
```

In JupyterLab, start the server at the repository root and run `%cd ..` as the first cell of each notebook.

* Notebooks 01–04 need at least two CUDA GPUs; the published results used four.
* Notebooks 03 and 04 skip work whose result already exists, so an interrupted execution continues where it stopped.
* Notebook 05 needs no GPU. With the results in this repository it reproduces every table and figure of the paper:

```bash
papermill notebooks/05_analysis.ipynb notebooks/05_analysis.ipynb --cwd .
```

* `python scripts/make_diagrams.py` redraws the schematic figures.

## Data

PASCAL VOC 2012 is not redistributed here: the archive is about 2 GB, and its images come from Flickr, whose terms of
use apply. `scripts/download_voc.sh` downloads the official archive and checks its MD5 checksum; see
`data/README.md` for the expected layout.

## Citation

If you use this code or these results, please cite the paper (see `CITATION.cff`):

```bibtex
@misc{kelompok7_syncbn_2026,
  title  = {Synchronized Batch Normalization Under Gradient Accumulation: Accuracy and Time Against
            Post-Local SGD for DeepLabV3 on Consumer GPUs},
  author = {Pratama, Difta Raditya and Kafi, Muhammad Kafanal and Irwansyah, Moch. Dafy and Faldin, Yafi Muhamad},
  year   = {2026},
  note   = {Department of Statistics, Institut Teknologi Sepuluh Nopember}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The results in `results/` are released under CC BY 4.0.
PASCAL VOC 2012 is subject to its own terms of use.
