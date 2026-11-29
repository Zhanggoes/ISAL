from time import time
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


@contextmanager
def _mapped_views(views, directory):
    """Store float64 inputs on disk in the original matmul conversion order."""
    with TemporaryDirectory(prefix='amv-', dir=directory) as temporary:
        mapped = []
        try:
            for index, view in enumerate(views):
                array = np.memmap(Path(temporary) / f'view{index}.bin',
                                  mode='w+', dtype=np.float64, shape=view.shape, order='C')
                mapped.append(array)
                # Write contiguous row blocks to avoid random disk writes.
                for start in range(0, view.shape[0], 128):
                    array[start:start + 128] = view[start:start + 128]
                array.flush()
            yield mapped
        finally:
            for array in mapped:
                array._mmap.close()


def amv(mv_data, m=1, max_iter=100, seed=42, ret_anchor=False, sample=1,
        info=True, info_iter=True, scratch_dir=None):
    options = dict(m=m, max_iter=max_iter, seed=seed, ret_anchor=ret_anchor,
                   sample=sample, info=info, info_iter=info_iter)
    # NumPy otherwise converts a full large float32 input into a temporary
    # float64 array on every mixed-dtype matrix multiply. File-backed inputs
    # avoid committing that extra memory; arithmetic remains float64.
    if scratch_dir is not None and max(view.nbytes for view in mv_data.data) >= 64 * 1024**2:
        with _mapped_views(mv_data.data, scratch_dir) as views:
            proxy = copy(mv_data)
            proxy.data = views
            return _amv(proxy, **options)
    return _amv(mv_data, **options)


def _amv(mv_data, m=1, max_iter=100, seed=42, ret_anchor=False, sample=1, info=True, info_iter=True):
    v = mv_data.v
    k = mv_data.k
    n = mv_data.data[-1].shape[1]
    r = int(m * k)
    if sample < 1:
        n = int(sample * n)
        indices = np.random.choice(mv_data.data[-1].shape[1], size=n, replace=False)
        data = []
        for vi in range(v):
            data.append(mv_data.data[vi][:, indices])
        if info:
            print(f"Using {sample * 100}%({n}) samples to init")
    else:
        data = mv_data.data
        if info:
            print(f"Using entire dataset ({n} samples) to init")
    np.random.seed(seed)
    A = [np.random.randn(mv_data.m_list[vi], r) for vi in range(v)]
    Z = [np.random.randn(r, n) for _ in range(v)]

    obj = []
    time_list = []
    start = time()

    for iter in range(max_iter):
        start_iter = time()
        # update Z
        for vi in range(v):
            Z[vi] = A[vi].T @ data[vi]

        # updata A
        for iv in range(v):
            Up, s, Vp = np.linalg.svd(data[iv] @ Z[iv].T, full_matrices=False)
            A[iv] = Up @ Vp

        # weight
        loss_recon_list = []
        for vi in range(v):
            # Reuse the product allocation for the residual. This computes
            # the same float64 subtraction while avoiding another d_v x N
            # temporary allocation during initialization of large datasets.
            residual = A[vi] @ Z[vi]
            np.subtract(data[vi], residual, out=residual)
            loss_recon_v = np.linalg.norm(residual, 'fro') ** 2
            del residual
            loss_recon_list.append(loss_recon_v)
        inverses = [1 / r for r in loss_recon_list]
        weight = [inv / sum(inverses) for inv in inverses]
        # loss
        loss = 0.
        for vi in range(v):
            loss += weight[vi] * loss_recon_list[vi]
        obj.append(loss)
        if info_iter:
            print(f"Iter {iter + 1}, loss: {obj[-1]:.5e}")
        time_list.append(time() - start_iter)

        # converge
        if iter > 2 and abs(obj[iter - 1] - obj[iter]) < 1e-8:
            break

    if info:
        print(f"Inited with {len(obj)} iters, time cost: {time() - start:.3f}s")
    if ret_anchor:
        return A
    else:
        return Z.T, time_list
