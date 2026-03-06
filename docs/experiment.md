# Experiment Setup

This section describes the experimental design used to evaluate the MADM recommendation system.

---

# Dataset

The experiment uses the **Laptop Price Dataset**.

The dataset contains several hundred laptop alternatives with multiple attributes.

Each laptop is considered as an **alternative**, and its specifications represent **decision criteria**.

---

# Selected Criteria

The following criteria are used in the experiment.

| Criteria | Type |
|--------|------|
| RAM | Benefit |
| CPU Frequency | Benefit |
| Primary Storage | Benefit |
| Secondary Storage | Benefit |
| Screen Size | Benefit |
| PPI | Benefit |
| Weight | Cost |
| Price | Cost |

---

# Weighting Methods

Two weighting methods are applied:

1. Entropy Weight Method  
2. Analytic Hierarchy Process (AHP)

Entropy provides objective weights based on dataset distribution, while AHP allows subjective decision-making.

---

# Ranking Methods

Three ranking strategies are evaluated.

1. SAW  
2. TOPSIS  
3. Hybrid (SAW + TOPSIS)

Each method produces a ranking of laptop alternatives.

---

# Evaluation Metrics

Several metrics are used to analyze the results.

### Ranking Comparison

The ranking results of different methods are compared.

### Spearman Rank Correlation

Spearman correlation measures the similarity between ranking outputs.

Values close to 1 indicate strong agreement.

---

# Rank Stability Testing

To evaluate the robustness of the system, **rank stability analysis** is conducted by slightly modifying criteria weights.

If ranking results remain consistent, the model is considered stable.

---

# Monte Carlo Simulation

Monte Carlo simulation generates hundreds of random weight combinations.

This experiment measures:

- how often an alternative becomes the best option
- how sensitive the ranking is to weight changes

---

# Visualization

Several visualizations are used:

- Decision map (SAW vs TOPSIS)
- Ranking tables
- Probability of top-ranked alternatives