import pandas as pd


def create_ranking(scores):
    ranking = scores.rank(ascending=False)
    return ranking