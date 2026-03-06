# Result Analysis

This section analyzes the results produced by the MADM recommendation system.

---

# Ranking Results

Both SAW and TOPSIS methods generate rankings for laptop alternatives.

The top-ranked laptops generally have:

- higher RAM
- faster CPU
- larger storage
- lighter weight
- lower price

These attributes significantly influence recommendation scores.

---

# Method Comparison

Although SAW and TOPSIS use different mathematical approaches, their ranking results are often similar.

This similarity is evaluated using **Spearman Rank Correlation**.

A high correlation value indicates that both methods produce consistent recommendations.

---

# Rank Stability Analysis

Rank stability testing shows how sensitive the ranking is to weight changes.

If small weight changes produce large ranking differences, the system may not be reliable.

Stable rankings indicate robust decision support.

---

# Monte Carlo Simulation

Monte Carlo simulation reveals which laptops consistently appear as top recommendations.

Alternatives with high winning probability can be considered **robust recommendations**.

These laptops perform well across multiple weighting scenarios.

---

# Decision Map Interpretation

The MADM Decision Map visualizes laptop alternatives using two axes:

X-axis → SAW score  
Y-axis → TOPSIS score

Alternatives located in the **upper-right quadrant** represent the best trade-off between criteria.

These products are strong recommendation candidates.

---

# Explainable Recommendation

The system provides explanations for recommended laptops by identifying the criteria contributing most to their scores.

This feature helps users understand why a particular product is recommended.

---

# Discussion

The results demonstrate that combining multiple MADM techniques provides a more comprehensive evaluation of alternatives.

Hybrid ranking and simulation-based analysis improve recommendation robustness.

---

# Conclusion

The developed system successfully demonstrates how MADM techniques can be integrated into an interactive decision support tool.

The approach allows users to:

- analyze multiple alternatives
- adjust decision criteria
- evaluate ranking stability
- generate explainable recommendations

This system can be extended to other decision-making scenarios beyond laptop selection.