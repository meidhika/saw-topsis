import numpy as np
import pandas as pd


def topsis_method(df, weights, benefit, cost):

    X = df.values

    norm = X / np.sqrt((X**2).sum(axis=0))

    weighted = norm * weights

    ideal_best = []
    ideal_worst = []

    for i,col in enumerate(df.columns):

        if col in benefit:
            ideal_best.append(weighted[:,i].max())
            ideal_worst.append(weighted[:,i].min())

        else:
            ideal_best.append(weighted[:,i].min())
            ideal_worst.append(weighted[:,i].max())

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    d_pos = np.sqrt(((weighted - ideal_best)**2).sum(axis=1))
    d_neg = np.sqrt(((weighted - ideal_worst)**2).sum(axis=1))

    score = d_neg / (d_pos + d_neg)

    return score