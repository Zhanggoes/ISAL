# Information-Selective Anchor Learning for Multi-View Clustering

PyTorch implementation of the proposed method for the main clustering experiments. The method learns feature participation for individual anchors, then uses response quality, relation fusion and neighborhood propagation to refine clustering assignments.

The 2026-11-30 revision uses the normalized propagation result directly as the final soft assignment on every dataset. Assignment retention and its confidence threshold have been removed. Feature participation, response-quality estimation, fusion, training losses and all other numerical settings are unchanged. See [the revision note](docs/inference-update-20261130.md).

## Requirements

Python 3.11. Install the tested dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data

Download the eight datasets from [ISAL_datasets.zip](https://github.com/Zhanggoes/ISAL/releases/download/data-v1/ISAL_datasets.zip) ([data release](https://github.com/Zhanggoes/ISAL/releases/tag/data-v1)). The archive contains the exact feature files used for the reference experiments.

Extract the archive into the repository root, the folder containing `run.py`. It creates/populates `data/` with the eight `.mat` files:

```text
ISAL/
  run.py
  data/
    BDGP.mat
    Caltech-5V.mat
    CCV.mat
    COIL20.mat
    cub_googlenet_doc2vec_c10.mat
    MNIST-USPS.mat
    MSRC.mat
    NUS-WIDE.mat
```

The dataset files are distributed as a separate release asset, so downloading the source code alone does not download the data. You can also keep them elsewhere and pass `--data-dir /path/to/data`. Names, dimensions and preprocessing are described in [data/README.md](data/README.md).

## Run

Run these commands in the folder containing `run.py`:

```bash
python run.py --check
python run.py --dataset all --data-dir /path/to/data --output-dir runs
python run.py --verify-results --output-dir runs
```

For one dataset:

```bash
python run.py --dataset MSRC --data-dir /path/to/data --output-dir runs_msrc
```

Training uses seed 42 and 100 epochs by default, with evaluation at the final epoch. `runs/main_results.csv` contains ACC, NMI and Purity in percent; each dataset folder contains its model and predictions. Existing runs are preserved: use a new `--output-dir` when repeating an experiment. Pass the same directory to `--verify-results`.

Previously saved `model.pt` files from this runner can be reevaluated without training:

```bash
python run.py --dataset CCV --data-dir /path/to/data --checkpoint /path/to/CCV/seed42/model.pt --output-dir runs_revised
```

Compatibility ignores only the retired retention options and reference-result metadata. Training, data, model and all active inference settings must match. Existing prediction files are not automatically updated: rerun inference into a new directory. The result verifier rejects records saved with a different configuration.

## Reference main results

Values are ACC / NMI / Purity (%), seed 42, final epoch 100:

| Dataset | ACC | NMI | Purity |
|---|---:|---:|---:|
| CUB | 88.50 | 85.45 | 88.50 |
| NUS-WIDE | 46.06 | 26.38 | 46.06 |
| MSRC | 97.62 | 95.00 | 97.62 |
| MNIST-USPS | 99.66 | 98.97 | 99.66 |
| Caltech-5V | 95.00 | 90.94 | 95.00 |
| BDGP | 99.28 | 97.82 | 99.28 |
| CCV | 33.86 | 30.95 | 36.41 |
| COIL20 | 82.15 | 88.40 | 82.15 |

Model and inference code are in `method/`, supporting utilities in `utils/`, and fixed configurations in `configs/`. The runner executes the complete main method. Updated ablation and parameter-sensitivity reference results are included in [results/](results/README.md); they are result records, not additional executable experiment entry points.

The fixed configurations were selected during development using benchmark labels. These are single-seed results, not averages over multiple seeds. Use the supplied dependency versions to reproduce the reference results. Large datasets require sufficient memory and at least 1 GB of temporary disk space. More options: `python run.py --help`.
