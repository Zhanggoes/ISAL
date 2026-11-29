"""Frozen-encoder response-quality estimation from the main experiment."""
import numpy as np
import torch
SIGMA, GAMMA, CHUNK, EPS = .05, .25, 1024, 1e-12

def normalize_response(u):
    y = torch.relu(u)
    return y / (y.sum(dim=-2, keepdim=True).clamp_min(1e-6) + 1e-12)

@torch.no_grad()
def transforms_for(model, inputs, full):
    transforms = []
    for view, (x, anchor, z) in enumerate(zip(inputs, full['A_eff'], full['view_coef'])):
        x = model._ensure_sample_first(x, view)
        gram = anchor.T @ anchor + model.lamb * torch.eye(anchor.shape[1])
        layer = model.fc_Z[view][-1]
        pre = layer(torch.linalg.solve(gram, anchor.T @ x.T).T).T
        assert torch.allclose(normalize_response(pre), z, atol=1e-7, rtol=1e-6)
        h = layer.weight.double() @ torch.linalg.solve(gram.double(), anchor.double().T)
        covariance = h @ h.T
        eigenvalues, eigenvectors = torch.linalg.eigh((covariance + covariance.T) / 2)
        assert float(eigenvalues.min()) > -1e-8 * max(1., float(eigenvalues.max()))
        factor = eigenvectors * eigenvalues.clamp_min(0).sqrt()[None, :]
        transforms.append(dict(preactivation=pre, factor=factor))
    return transforms

def finalize_moments(moments, n, m):
    sum_mean, sum_square, sum_noise = moments
    mean_variance = ((sum_square - sum_mean.square() / n) / (n - 1)).clamp_min(0)
    u = sum_noise / n
    t = (mean_variance - u / m).clamp_min(0)
    xi = t / (t + u + EPS)
    return u, mean_variance, t, xi


@torch.no_grad()
def estimate(transforms, m, seed):
    weights, arrays = [], {}
    for view, transform in enumerate(transforms):
        pre, factor = transform['preactivation'], transform['factor']
        r, n = pre.shape
        generator = torch.Generator().manual_seed(seed + 1009 * view)
        moments = torch.zeros(3, r, dtype=torch.float64)
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            length = end - start
            gaussian = torch.randn(r, m * length, generator=generator, dtype=torch.float64)
            noise = (factor @ gaussian).reshape(r, m, length).permute(1, 0, 2).float()
            y = normalize_response(pre[:, start:end][None] + SIGMA * noise).double()
            mu = y.mean(0)
            moments[0] += mu.sum(1)
            moments[1] += mu.square().sum(1)
            moments[2] += y.var(0, correction=1).sum(1)
        u, mv, t, xi_tensor = finalize_moments(moments, n, m)
        xi = xi_tensor.numpy()
        weight = 1 + GAMMA * np.tanh((xi - xi.mean()) / (xi.std(ddof=0) + EPS))
        w = torch.tensor(weight, dtype=torch.float32)
        assert np.isfinite(xi).all() and np.all((xi >= 0) & (xi <= 1))
        assert torch.isfinite(w).all() and bool((w >= 1 - GAMMA).all()) and bool((w <= 1 + GAMMA).all())
        weights.append(w)
        for key, value in [('xi', xi), ('U', u.numpy()), ('T', t.numpy()),
                           ('mean_response_variance', mv.numpy()), ('weight', w.numpy())]:
            arrays[f'{key}_view{view}'] = value
    return weights, arrays
