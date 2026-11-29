"""Shared dense-relation inference for all eight main-experiment datasets."""
import numpy as np
import torch
from . import graph_fusion, response_quality


@torch.no_grad()
def infer_model(model, inputs, config, epoch_index=99):
    """Estimate response quality and refine assignments without true labels."""
    if config['inference_backend'] != 'dense':
        raise ValueError('This release uses the dense relation pipeline for every dataset.')
    model.eval()
    full = model(inputs, test=True, epoch=epoch_index)
    transforms = response_quality.transforms_for(model, inputs, full)
    settings = config['stability']
    weights, quality_arrays = response_quality.estimate(transforms, settings['M'], settings['perturbation_seed'])
    output = {key: full[key] for key in ('view_coef', 'Q_list', 'Q_mean')}
    scores, diagnostics = infer_output(output, weights, config)
    return scores, diagnostics, quality_arrays


def infer_output(output, weights, config):
    """Build full view relations, fuse them, then perform symmetric-KNN propagation."""
    if config['inference_backend'] != 'dense':
        raise ValueError('Expected dense inference.')
    params = config['inference']
    prepared = graph_fusion.dense_prepare(output, weights, params)
    transition, view_weights = graph_fusion.dense_transition(prepared, params, True)
    base = graph_fusion.base_score(prepared, view_weights, params['semantic_weight'])
    propagated = base
    for _ in range(params['propagation_steps']):
        propagated = transition @ propagated
    score = graph_fusion.finish(base, propagated, params)
    if not np.isfinite(score).all():
        raise FloatingPointError('Final inference produced non-finite scores.')
    return score, dict(view_weights=list(map(float, view_weights)),
                       view_alignment=list(map(float, prepared['quality'])))
