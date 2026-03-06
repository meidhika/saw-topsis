def explain_recommendation(criteria_row, weights):
    contributions = criteria_row * weights
    explanation = contributions.sort_values(ascending=False)
    return explanation.head(3)