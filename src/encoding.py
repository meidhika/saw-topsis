import pandas as pd

def encode_categorical(df):
    steps = []
    categorical_cols = df.select_dtypes(include="object").columns
    encoded_df = df.copy()
    for col in categorical_cols:
        encoded_df[col] = encoded_df[col].astype("category").cat.codes
        steps.append({
            "step":f"Encode {col}",
            "reason":"Mengubah data kategorikal menjadi numerik agar dapat diproses oleh MADM"
        })
    return encoded_df, steps