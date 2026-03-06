# Research Methodology

This research develops a **Decision Support System (DSS)** for product recommendation using Multiple Attribute Decision Making (MADM) methods.

The objective is to evaluate and compare several MADM techniques for generating robust recommendations based on multiple criteria.

The case study used in this research is **laptop recommendation** using a public dataset.

---

# Research Framework

The research framework consists of several stages:

Dataset Collection  
→ Data Preprocessing  
→ Criteria Selection  
→ Cost and Benefit Classification  
→ Criteria Weight Calculation  
→ MADM Ranking  
→ Method Comparison  
→ Stability Analysis  
→ Recommendation Generation

---

# Dataset

The dataset used in this research is the **Laptop Price Dataset** obtained from Kaggle.

The dataset contains various attributes describing laptop specifications such as:

- Company
- Product
- TypeName
- Operating System
- RAM
- CPU Frequency
- Storage Capacity
- Screen Size
- Screen Resolution
- Weight
- Price

These attributes are used to evaluate alternatives based on user preferences.

---

# Data Preprocessing

Several preprocessing steps are applied to ensure the dataset is suitable for MADM analysis.

### Feature Engineering

A new feature called **Pixel Per Inch (PPI)** is calculated using screen resolution and screen size.

PPI formula:

PPI = √(ScreenWidth² + ScreenHeight²) / ScreenSize

This feature represents display sharpness.

---

### Categorical Encoding

Categorical variables such as:

- Company
- TypeName
- Operating System

are converted into numerical values using **categorical encoding** so that they can be processed by MADM algorithms.

---

# Criteria Classification

The criteria used in this study are classified into two categories.

### Benefit Criteria

Higher values indicate better performance.

Examples:

- RAM
- CPU Frequency
- Storage Capacity
- Screen Resolution
- Screen Size

---

### Cost Criteria

Lower values indicate better performance.

Examples:

- Weight
- Price

---

# Criteria Weighting

Two weighting techniques are implemented.

## Entropy Weight

Entropy weighting is used to determine objective weights based on data variability.

Attributes with greater variation receive higher importance.

---

## AHP (Analytic Hierarchy Process)

AHP uses pairwise comparison between criteria to determine subjective importance.

Decision makers assign relative importance values between criteria.

---

# Ranking Methods

Several MADM ranking techniques are used.

### Simple Additive Weighting (SAW)

SAW calculates the final score of each alternative by summing weighted normalized criteria.

### Technique for Order Preference by Similarity to Ideal Solution (TOPSIS)

TOPSIS ranks alternatives based on their distance to the ideal and anti-ideal solutions.

---

# Hybrid Ranking

The system also supports hybrid ranking by combining results from multiple MADM methods.

Example:

Hybrid Score = (SAW + TOPSIS) / 2

---

# Advanced Analysis

To evaluate recommendation reliability, several additional analyses are performed.

### Rank Stability Analysis

Evaluates how stable ranking results are when criteria weights change.

### Monte Carlo Simulation

Generates random weight distributions to analyze the probability of alternatives becoming the best choice.

### Rank Correlation Analysis

Spearman Rank Correlation is used to measure similarity between ranking results of different MADM methods.

---

# System Implementation

The decision support system is implemented using:

- Python
- Streamlit
- Pandas
- NumPy
- SciPy
- Matplotlib

The system provides both **automatic and manual recommendation modes**.