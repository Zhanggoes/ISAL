"""Load the eight published MATLAB feature sets with the original preprocessing."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.io import loadmat
from .MVDataset import MVDataset


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def load_dataset(config, data_dir):
    path = Path(data_dir).expanduser().resolve() / config['data_file']
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. See README.md or set --data-dir.')
    actual_hash = file_sha256(path)
    mat = loadmat(path)
    labels = mat.pop('Y').astype(np.int32).reshape(-1)
    views = []
    for index, dimension in enumerate(config['model']['m_list']):
        key = f'X{index + 1}'
        if key not in mat:
            raise ValueError(f'{path.name} is missing MATLAB variable {key}.')
        # Release each original (often float64) MAT array after conversion.
        # Retaining all originals through shuffle doubles peak memory on CCV.
        view = mat.pop(key).astype(np.float32)
        if view.shape[0] == len(labels):
            view = view.T
        if view.shape != (dimension, len(labels)):
            raise ValueError(f'{key}: expected {(dimension, len(labels))}, got {view.shape}.')
        if not np.isfinite(view).all():
            raise ValueError(f'{key} contains non-finite features.')
        views.append(view)
    del mat, view
    dataset = MVDataset(views, labels)
    if dataset.n != config['samples'] or dataset.k != config['model']['k']:
        raise ValueError(f'Unexpected sample/class count for {config["dataset"]}: '
                         f'{dataset.n} samples, {dataset.k} classes.')
    dataset.shuffle(seed=config['data_order_seed'])
    dataset.standard_data()
    return dataset, actual_hash
