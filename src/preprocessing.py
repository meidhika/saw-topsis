import pandas as pd
import numpy as np


def preprocess_data(file):

    df = pd.read_csv(file)

    steps = []

    steps.append({
        "step":"Load Dataset",
        "reason":"Dataset dimuat dari file CSV"
    })

    # membuat fitur PPI
    df["PPI"] = ((df["ScreenW"]**2 + df["ScreenH"]**2)**0.5) / df["Inches"]

    steps.append({
        "step":"Create PPI",
        "reason":"Pixel Per Inch menggambarkan ketajaman layar laptop"
    })

    identity = df[[
        "Company",
        "Product",
        "TypeName",
        "OS"
    ]]

    criteria_cols = [
        "Ram",
        "CPU_freq",
        "PrimaryStorage",
        "SecondaryStorage",
        "PPI",
        "Inches",
        "Weight",
        "Price_euros"
    ]

    criteria = df[criteria_cols]

    benefit = [
        "Ram",
        "CPU_freq",
        "PrimaryStorage",
        "SecondaryStorage",
        "PPI",
        "Inches"
    ]

    cost = [
        "Weight",
        "Price_euros"
    ]

    steps.append({
        "step":"Select MADM Criteria",
        "reason":"Memilih fitur numerik yang relevan untuk evaluasi laptop"
    })

    return identity, criteria, benefit, cost, steps