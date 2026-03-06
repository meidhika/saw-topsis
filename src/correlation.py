from scipy.stats import spearmanr

def compare_rankings(rank1, rank2):
    corr, _ = spearmanr(rank1, rank2)
    return corr