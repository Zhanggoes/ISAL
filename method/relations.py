"""Numerical graph primitives used by the main experiment."""
import numpy as np
import torch
from sklearn.preprocessing import normalize
RELATION_TYPES = {"cosine", "shared"}

def _cosine_graph(feature) -> np.ndarray:
    if isinstance(feature, torch.Tensor):
        feature = feature.detach().cpu().numpy()
    feature = normalize(np.asarray(feature, dtype=np.float32))
    graph = feature @ feature.T
    np.maximum(graph, 0.0, out=graph)
    return graph


def _offdiag_alignment(first: np.ndarray, second: np.ndarray) -> float:
    n = first.shape[0]
    count = float(n * n - n)
    if count <= 0:
        return 0.0
    sum_x = float(first.sum(dtype=np.float64) - np.trace(first))
    sum_y = float(second.sum(dtype=np.float64) - np.trace(second))
    sum_xy = float(
        np.einsum("ij,ij->", first, second, dtype=np.float64)
        - np.einsum("ii,ii->", first, second, dtype=np.float64)
    )
    sum_x2 = float(
        np.einsum("ij,ij->", first, first, dtype=np.float64)
        - np.einsum("ii,ii->", first, first, dtype=np.float64)
    )
    sum_y2 = float(
        np.einsum("ij,ij->", second, second, dtype=np.float64)
        - np.einsum("ii,ii->", second, second, dtype=np.float64)
    )
    centered_xy = sum_xy - (sum_x * sum_y / count)
    centered_x2 = max(sum_x2 - (sum_x * sum_x / count), 0.0)
    centered_y2 = max(sum_y2 - (sum_y * sum_y / count), 0.0)
    denominator = np.sqrt(centered_x2) * np.sqrt(centered_y2)
    return float(centered_xy / max(denominator, 1e-12))

def symmetric_knn_graph(similarity: np.ndarray, neighbors: int) -> np.ndarray:
    n = similarity.shape[0]
    neighbors = min(max(int(neighbors), 1), n - 1)
    score = similarity.copy()
    np.fill_diagonal(score, -np.inf)
    indices = np.argpartition(score, -neighbors, axis=1)[:, -neighbors:]
    directed = np.zeros((n, n), dtype=bool)
    directed[np.arange(n)[:, None], indices] = True
    mask = directed | directed.T
    graph = np.where(mask, np.maximum(similarity, similarity.T), 0.0)
    np.fill_diagonal(graph, 1.0)
    return graph

def _row_normalize(score: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    score = np.maximum(np.asarray(score, dtype=np.float32), 0.0)
    return score / np.maximum(score.sum(axis=1, keepdims=True), eps)


def _strong_relation_graph(
    coefficient: torch.Tensor,
    reliability: torch.Tensor,
    mass_ratio: float,
    relation_type: str,
    eps: float,
) -> tuple[np.ndarray, torch.Tensor]:
    if not 0.0 < mass_ratio <= 1.0:
        raise ValueError("mass_ratio must lie in (0, 1].")
    relation_type = str(relation_type).lower()
    if relation_type not in RELATION_TYPES:
        raise ValueError(f"relation_type must be one of {sorted(RELATION_TYPES)}.")

    probability = coefficient.detach().cpu().float().clamp_min(0.0)
    probability = probability * reliability.detach().cpu().float()[:, None]
    probability = probability / probability.sum(dim=0, keepdim=True).clamp_min(eps)

    values, indices = torch.sort(probability, dim=0, descending=True)
    keep = (torch.cumsum(values, dim=0) - values) < float(mass_ratio)
    support = torch.zeros_like(probability).scatter(
        0,
        indices,
        keep.to(probability.dtype),
    )
    strong = probability * support
    strong = strong / strong.sum(dim=0, keepdim=True).clamp_min(eps)

    if relation_type == "cosine":
        feature = strong.T
    else:
        feature = support.T.float() * reliability.sqrt()[None, :]
    graph = _cosine_graph(feature)
    return graph.astype(np.float32), strong
