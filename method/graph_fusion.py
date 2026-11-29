"""Dense amplitude relations, view fusion and final allocation."""
import numpy as np
import torch
from . import relations as engine

def prepare(output, weights, params):
    q_arrays = [engine._row_normalize(q.numpy(), 1e-8) for q in output['Q_list']]
    graphs = []
    for coef, weight in zip(output['view_coef'], weights):
        raw, _ = engine._strong_relation_graph(coef, torch.ones_like(weight), params['mass_ratio'], params['relation_type'], 1e-8)
        gated, _ = engine._strong_relation_graph(coef, weight, params['mass_ratio'], params['relation_type'], 1e-8)
        blend = params['gate_relation_blend']
        graphs.append(((1.0-float(blend))*raw+float(blend)*gated).astype(np.float32))
        del raw, gated
    # Sum views in the same float32 order as np.mean(..., axis=0), without
    # materializing both a list of V graphs and a second V x N x N stack.
    reference = np.zeros((len(q_arrays[0]), len(q_arrays[0])), dtype=np.float32)
    for q in q_arrays:
        semantic = engine._cosine_graph(q)
        np.add(reference, semantic, out=reference)
        del semantic
    reference /= len(q_arrays)
    quality = np.asarray([engine._offdiag_alignment(graph, reference) for graph in graphs], dtype=np.float32)
    del reference
    return dict(graphs=graphs, quality=quality, q_arrays=q_arrays,
                base=engine._row_normalize(output['Q_mean'].numpy(),1e-8))


def view_weights(prepared, temperature, adaptive):
    if not adaptive:
        return np.full(len(prepared['graphs']), 1.0/len(prepared['graphs']), dtype=np.float32)
    logits = prepared['quality']/max(float(temperature),1e-8)
    logits -= logits.max()
    weights = np.exp(logits)
    weights /= np.maximum(weights.sum(),1e-8)
    return weights


def fused_graph(prepared, params, adaptive):
    weights = view_weights(prepared, params['view_temperature'], adaptive)
    fused = sum(float(w)*g for w,g in zip(weights,prepared['graphs']))
    if params['relation_power'] != 1:
        fused = np.power(fused, float(params['relation_power']))
    return fused, weights


def transition(fused, params):
    graph = engine.symmetric_knn_graph(fused, neighbors=int(params['neighbors']))
    np.fill_diagonal(graph, float(params['self_loop_weight']))
    return graph/np.maximum(graph.sum(axis=1,keepdims=True),1e-8)


def base_score(prepared, weights, semantic):
    base = prepared['base']
    if semantic > 0:
        weighted = engine._row_normalize(sum(float(w)*q for w,q in zip(weights,prepared['q_arrays'])),1e-8)
        base = engine._row_normalize((1.0-semantic)*base+semantic*weighted,1e-8)
    return base


def finish(base, propagated, params):
    residual = float(params['residual_weight'])
    score = engine._row_normalize((1.0-residual)*base+residual*propagated,1e-8)
    if params['confidence_preserving']:
        changed = score.argmax(1) != base.argmax(1)
        accepted = (~changed)|(score.max(1) >= base.max(1)-params['confidence_margin'])
        score = engine._row_normalize(np.where(accepted[:,None],score,base),1e-8)
    return score.astype(np.float32)

def dense_prepare(output, weights, params):
    """Original operations; N>=5000 preserves disk engine's block order."""
    import numpy as np
    import torch
    from . import graph_fusion as s
    if len(output['Q_mean']) < 5000:
        return s.prepare(output, weights, params)
    qs = [s.engine._row_normalize(q.numpy(),1e-8) for q in output['Q_list']]
    n = len(qs[0])
    reference = np.zeros((n,n),dtype=np.float32)
    for q in qs:
        graph = s.engine._cosine_graph(q)
        np.add(reference,graph,out=reference)
        del graph
    reference /= len(qs)
    graphs, quality = [], []
    blend = float(params['gate_relation_blend'])
    for coef,w in zip(output['view_coef'],weights):
        graph,_ = s.engine._strong_relation_graph(coef,w,params['mass_ratio'],params['relation_type'],1e-8)
        saved = graph.copy()
        del graph
        if blend != 1.:
            raw,_ = s.engine._strong_relation_graph(coef,torch.ones_like(w),params['mass_ratio'],params['relation_type'],1e-8)
            for start in range(0,n,128):
                saved[start:start+128] = (1.-blend)*raw[start:start+128]+blend*saved[start:start+128]
            del raw
        quality.append(s.engine._offdiag_alignment(saved,reference))
        graphs.append(saved)
    return dict(graphs=graphs,quality=np.asarray(quality,dtype=np.float32),q_arrays=qs,
                base=s.engine._row_normalize(output['Q_mean'].numpy(),1e-8))


def dense_transition(prepared, params, adaptive):
    import numpy as np
    from . import graph_fusion as s
    n = len(prepared['base'])
    if n < 5000:
        fused,vw = s.fused_graph(prepared,params,adaptive)
        return s.transition(fused,params),vw
    vw = s.view_weights(prepared,params['view_temperature'],adaptive)
    fused = np.empty((n,n),dtype=np.float32)
    for start in range(0,n,128):
        block = sum(float(w)*g[start:start+128] for w,g in zip(vw,prepared['graphs']))
        if params['relation_power'] != 1:
            block = np.power(block,float(params['relation_power']))
        fused[start:start+128] = block
    directed = np.zeros((n,n),dtype=bool)
    k = min(max(int(params['neighbors']),1),n-1)
    for start in range(0,n,128):
        stop = min(start+128,n)
        block = fused[start:stop].copy()
        block[np.arange(stop-start),np.arange(start,stop)] = -np.inf
        idx = np.argpartition(block,-k,axis=1)[:,-k:]
        directed[np.arange(start,stop)[:,None],idx] = True
    trans = np.empty((n,n),dtype=np.float32)
    for start in range(0,n,128):
        stop = min(start+128,n)
        mask = directed[start:stop] | directed.T[start:stop]
        block = np.where(mask,np.maximum(fused[start:stop],fused.T[start:stop]),0.)
        block[np.arange(stop-start),np.arange(start,stop)] = float(params['self_loop_weight'])
        trans[start:stop] = block/np.maximum(block.sum(axis=1,keepdims=True),1e-8)
    return trans,vw
