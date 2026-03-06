import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def rank_stability(df, weights, benefit, cost, method, iterations=50):
    base_score = method(df, weights, benefit, cost)
    base_rank = base_score.rank(ascending=False)
    correlations = []
    for _ in range(iterations):
        noise = np.random.normal(0,0.05,len(weights))
        new_weights = weights + noise
        new_weights = np.abs(new_weights)
        new_weights = new_weights / new_weights.sum()
        new_score = method(df, new_weights, benefit, cost)
        new_rank = new_score.rank(ascending=False)
        corr,_ = spearmanr(base_rank,new_rank)
        correlations.append(corr)
    return correlations