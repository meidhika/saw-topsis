import pandas as pd

def sensitivity_analysis(df, weights, method):
    results = []
    for i in range(len(weights)):
        new_weights = weights.copy()
        new_weights[i] = new_weights[i] * 1.2
        new_weights = new_weights / new_weights.sum()
        score = method(df, new_weights)
        results.append(score.mean())
    return results