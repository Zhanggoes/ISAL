"""Permutation-invariant clustering metrics; inputs are truth then prediction."""
def measures(truth, prediction):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    _, a = np.unique(np.asarray(truth).reshape(-1), return_inverse=True)
    _, b = np.unique(np.asarray(prediction).reshape(-1), return_inverse=True)
    matrix = np.zeros((a.max()+1, b.max()+1), dtype=np.int64)
    np.add.at(matrix, (a,b), 1)
    i,j = linear_sum_assignment(-matrix)
    return dict(acc=float(matrix[i,j].sum()/len(a)),
        nmi=float(normalized_mutual_info_score(a,b,average_method='arithmetic')),
        purity=float(matrix.max(0).sum()/len(a)), ari=float(adjusted_rand_score(a,b)))
