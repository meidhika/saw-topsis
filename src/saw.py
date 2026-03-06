import numpy as np
import pandas as pd


def saw_method(df, weights, benefit, cost):
    X = df.copy()
    for col in benefit:
        X[col] = X[col] / X[col].max()
    for col in cost:
        X[col] = X[col].min() / X[col]
    weighted = X * weights
    score = weighted.sum(axis=1)
    return score