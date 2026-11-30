# Data

Download [ISAL_datasets.zip](https://github.com/Zhanggoes/ISAL/releases/download/data-v1/ISAL_datasets.zip) from the [data release](https://github.com/Zhanggoes/ISAL/releases/tag/data-v1) and extract it into the repository root. The archive supplies the eight MATLAB feature files listed below in `data/`. The source-code download alone does not include the datasets. The runner loads them from this directory by default; alternatively pass their existing directory with `--data-dir`.

| Dataset | File | Samples | Classes | View dimensions |
|---|---|---:|---:|---|
| CUB | `cub_googlenet_doc2vec_c10.mat` | 600 | 10 | 1024, 300 |
| NUS-WIDE | `NUS-WIDE.mat` | 1600 | 8 | 64, 144, 73, 128, 225, 500 |
| MSRC | `MSRC.mat` | 210 | 7 | 24, 512, 256, 254 |
| MNIST-USPS | `MNIST-USPS.mat` | 5000 | 10 | 784, 784 |
| Caltech-5V | `Caltech-5V.mat` | 1400 | 7 | 40, 254, 1984, 512, 928 |
| BDGP | `BDGP.mat` | 2500 | 5 | 1750, 79 |
| CCV | `CCV.mat` | 6773 | 20 | 5000, 5000, 4000 |
| COIL20 | `COIL20.mat` | 1440 | 20 | 1024, 3304, 6750 |

Each file contains `Y` (labels) and `X1`, `X2`, ... (view features, samples-by-features or features-by-samples). The loader standardizes each view. Use the feature versions listed above; other versions may give different results.

The data-containing bundle is for local reproduction. Confirm the original dataset providers' redistribution terms before sharing data publicly.
