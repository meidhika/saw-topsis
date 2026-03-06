import numpy as np
import pandas as pd


def monte_carlo_simulation(df, benefit, cost, method, simulations=500):
    n = df.shape[1]
    win_counter = np.zeros(len(df))
    for _ in range(simulations):
        weights = np.random.rand(n)
        weights = weights / weights.sum()
        score = method(df, weights, benefit, cost)
        winner = score.idxmax()
        win_counter[winner] += 1
    probability = win_counter / simulations
    return probability