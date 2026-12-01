# Information-Selective Anchor Learning for Multi-View Clustering

PyTorch implementation of the complete model.

## Requirements

Python 3.11:

```bash
python -m pip install -r requirements.txt
```

## Data

The eight MATLAB datasets are in `data/`. Download them before running. `CCV.mat`, `Caltech-5V.mat` and `COIL20.mat` use Git LFS; use **Download raw file** on their file pages, or clone with Git LFS installed. You can also download all eight datasets in [ISAL_datasets.zip](https://github.com/Zhanggoes/ISAL/releases/download/data-v1/ISAL_datasets.zip) and extract it into the repository root.

## Run

```bash
python run.py --dataset all
```

For one dataset:

```bash
python run.py --dataset MSRC
```

Default settings: CPU, seed 42, 100 epochs. Results are saved to `runs/`. Use a new `--output-dir` when repeating an experiment. For CUDA training, add `--device cuda`; final inference uses CPU. Data is not downloaded automatically.
