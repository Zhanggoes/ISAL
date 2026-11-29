# Information-Selective Anchor Learning for Multi-View Clustering

PyTorch implementation of the proposed method for the main clustering experiments. The method learns feature participation for individual anchors, then uses response quality, relation fusion and neighborhood propagation to refine clustering assignments.

## Requirements

Python 3.11. Install the tested dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data

This local bundle includes all eight MATLAB feature files in `data/`; no additional copying is required. Their format and dimensions are listed in [data/README.md](data/README.md).

## Run

Run these commands in the extracted folder containing `run.py`:

```bash
# Train and evaluate all eight datasets
python run.py --dataset all

# Compare the completed results with the paper
python run.py --verify-results
```

To run only one dataset instead, use a separate output folder:

```bash
python run.py --dataset MSRC --output-dir runs_msrc
```

By default, training runs for 100 epochs on CPU, with evaluation at the final epoch. `runs/main_results.csv` contains ACC, NMI and Purity in percent; each dataset folder contains its model and predictions. Existing runs are preserved: use a new `--output-dir` when repeating an experiment. Pass the same output directory to `--verify-results` when checking a custom run.

Model and inference code are in `method/`, supporting utilities in `utils/`, and dataset configurations in `configs/`. This release runs the proposed method only; comparison methods and ablations are outside its scope.

The fixed configurations were selected during development using benchmark labels. Use the supplied dependency versions to reproduce the reference results. Large datasets require sufficient memory and at least 1 GB of temporary disk space. More options: `python run.py --help`.

## Acknowledgements

The backbone builds on [BONE (AAAI 2026)](https://github.com/NuclearLemon/BONE). Attribution and licensing notes are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
