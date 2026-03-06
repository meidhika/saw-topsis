import numpy as np

def ahp_weight(matrix):
    eigvals, eigvecs = np.linalg.eig(matrix)
    max_index = eigvals.argmax()
    weights = eigvecs[:,max_index].real
    weights = weights / weights.sum()
    return weights