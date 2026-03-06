import numpy as np
import pandas as pd


def entropy_weight(df):
    data = df.values
    m, n = data.shape
    norm = data / data.sum(axis=0)
    entropy = (-1/np.log(m)) * (norm * np.log(norm + 1e-9)).sum(axis=0)
    d = 1 - entropy
    weights = d / d.sum()
    return weights