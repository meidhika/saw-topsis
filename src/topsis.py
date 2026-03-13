import pandas as pd
import numpy as np

def calculate_topsis(df, criteria_config):
    df_result = df.copy()
    df_result['Urutan_Asli'] = df_result.index + 1
    
    # 1. Normalisasi Vektor & Pembobotan (Matriks Y)
    norm_weight_cols = []
    for col, config in criteria_config.items():
        # Pastikan data numerik
        df_result[col] = pd.to_numeric(df_result[col], errors='coerce').fillna(0)
        
        # Menghitung penyebut (Akar dari jumlah kuadrat)
        pembagi = np.sqrt((df_result[col]**2).sum())
        if pembagi == 0: 
            pembagi = 1 # Mencegah pembagian dengan nol
            
        norm_col = f"{col}_norm_weight"
        norm_weight_cols.append(norm_col)
        
        # Eksekusi: (Nilai / Pembagi) * Bobot
        df_result[norm_col] = (df_result[col] / pembagi) * config['weight']

    # 2. Menentukan Solusi Ideal Positif (A+) dan Negatif (A-)
    ideal_pos = {}
    ideal_neg = {}
    
    for col, config in criteria_config.items():
        norm_col = f"{col}_norm_weight"
        if config['type'] == 'Benefit':
            ideal_pos[norm_col] = df_result[norm_col].max()
            ideal_neg[norm_col] = df_result[norm_col].min()
        else: # Cost (Dibalik)
            ideal_pos[norm_col] = df_result[norm_col].min()
            ideal_neg[norm_col] = df_result[norm_col].max()

    # 3. Menghitung Jarak Solusi Ideal (D+ dan D-)
    df_result['D_Plus'] = 0.0
    df_result['D_Minus'] = 0.0
    
    for col in criteria_config.keys():
        norm_col = f"{col}_norm_weight"
        df_result['D_Plus'] += (df_result[norm_col] - ideal_pos[norm_col])**2
        df_result['D_Minus'] += (df_result[norm_col] - ideal_neg[norm_col])**2
        
    df_result['D_Plus'] = np.sqrt(df_result['D_Plus'])
    df_result['D_Minus'] = np.sqrt(df_result['D_Minus'])

    # 4. Menghitung Nilai Preferensi (Skor V)
    # Rumus TOPSIS: V = D- / (D+ + D-)
    df_result['Skor_V'] = df_result['D_Minus'] / (df_result['D_Plus'] + df_result['D_Minus'])
    df_result['Skor_V'] = df_result['Skor_V'].fillna(0)

    # 5. Perankingan
    df_result['Rank'] = df_result['Skor_V'].rank(ascending=False, method='min')
    df_result = df_result.sort_values(by='Rank').reset_index(drop=True)
    
    return df_result, norm_weight_cols, ideal_pos, ideal_neg