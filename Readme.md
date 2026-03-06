
# Intelligent Recommendation System using MADM

This project implements a **Decision Support System (DSS)** for product recommendation using Multiple Attribute Decision Making (MADM) methods.

The system is designed as an **interactive research tool** for analyzing product alternatives using several decision-making techniques.

The case study used in this project is **Laptop Recommendation** based on a public dataset from Kaggle.

---

# Features

The system provides two main modes:

### Automatic System
Automatically processes dataset and generates recommendations using predefined criteria.

Pipeline:

Dataset  
→ Preprocessing  
→ Criteria detection  
→ Cost / Benefit classification  
→ Entropy Weighting  
→ SAW Ranking  
→ TOPSIS Ranking  
→ Recommendation Output

---

### Manual System

Interactive decision analysis where users can:

• Upload custom dataset  
• Select criteria manually  
• Define cost and benefit attributes  
• Choose weighting methods  
• Select ranking methods  

---

# Implemented MADM Methods

The system includes several Multi Attribute Decision Making techniques:

### SAW (Simple Additive Weighting)

Used to compute the overall score of each alternative.

\[
R_{ij} = \frac{x_{ij}}{max(x_{ij})}
\]

\[
V_i = \sum w_j R_{ij}
\]

---

### TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)

Evaluates alternatives based on distance to ideal solution.

\[
C_i = \frac{D_i^-}{D_i^+ + D_i^-}
\]

---

### AHP (Analytic Hierarchy Process)

Used for criteria weighting based on pairwise comparison.

---

### Entropy Weight Method

Objective weighting based on data variability.

---

# Advanced Decision Analysis

This system also includes several advanced analytical tools.

### Rank Stability Analysis

Measures how stable the ranking is when criteria weights change.

---

### Monte Carlo Weight Simulation

Simulates hundreds of random weight combinations to analyze:

• probability of alternatives becoming the best choice  
• robustness of recommendation results

---

### MADM Decision Map

Visualizes alternatives in decision space.

Example:

X-axis → SAW Score  
Y-axis → TOPSIS Score

---

### Spearman Rank Correlation

Compares ranking consistency between different MADM methods.

---

### Explainable Recommendation

Provides explanation of the top recommended product by showing the most influential criteria.

---

# Project Structure

```
sistem-rekomendasi-cerdas
│
├── app.py
│
├── data
│   └── laptop_prices.csv
│
├── src
│
│   ├── preprocessing.py
│   ├── encoding.py
│   ├── entropy_weight.py
│   ├── ahp.py
│   ├── saw.py
│   ├── topsis.py
│   ├── correlation.py
│   ├── explain.py
│   ├── monte_carlo.py
│   ├── rank_stability.py
│   ├── sensitivity.py
│   └── decision_map.py
│
├── requirements.txt
│
└── README.md
```

---

# Installation

Clone repository

```bash
git clone https://github.com/username/madm-recommendation-system
cd madm-recommendation-system
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Run Application

Start the Streamlit application

```bash
streamlit run app.py
```

Open in browser

```
http://localhost:8501
```

---

# Dataset

This project uses the **Laptop Price Dataset** from Kaggle.

Example attributes:

- Company
- Product
- TypeName
- Operating System
- RAM
- CPU Frequency
- Storage
- Screen Size
- Weight
- Price

---

# Example Workflow

1 Upload dataset  
2 Automatic preprocessing  
3 Select decision criteria  
4 Define cost and benefit attributes  
5 Compute criteria weights  
6 Apply MADM methods  
7 Analyze ranking results  
8 Generate product recommendation  

---

# Research Contribution

This project extends traditional MADM recommendation systems by integrating:

• Multi-method ranking  
• Weight simulation  
• Ranking stability analysis  
• Explainable recommendation  
• Interactive decision visualization

---

# Technologies

Python  
Streamlit  
Pandas  
NumPy  
SciPy  
Matplotlib

---

# License

This project is for academic and research purposes.