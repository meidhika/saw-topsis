import pandas as pd
import numpy as np

def calculate_hybrid_saw_topsis(df, criteria_config):
    df_result = df.copy()
    df_result['Urutan_Asli'] = df_result.index + 1
    
    norm_weight_cols = []
    
    # 1. FASE SAW: Normalisasi Min-Max & Pembobotan
    for col, config in criteria_config.items():
        df_result[col] = pd.to_numeric(df_result[col], errors='coerce').fillna(0)
        c_type = config['type']
        weight = config['weight']
        
        # Normalisasi ala SAW
        if c_type == 'Benefit':
            max_val = df_result[col].max()
            norm_val = 0 if max_val == 0 else df_result[col] / max_val
        else: # Cost
            min_val = df_result[col].min()
            norm_val = df_result.apply(lambda x: 0 if x[col] == 0 else min_val / x[col], axis=1)
            
        norm_col = f"{col}_norm_weight"
        norm_weight_cols.append(norm_col)
        
        # Langsung dikalikan bobot (Matriks Y)
        df_result[norm_col] = norm_val * weight

    # 2. FASE TOPSIS: Solusi Ideal Positif (A+) dan Negatif (A-)
    # KARENA SAW SUDAH MEMBALIK COST, MAKA SEMUA KOLOM SEKARANG BERSIFAT "BENEFIT"
    ideal_pos = {}
    ideal_neg = {}
    
    for col in criteria_config.keys():
        norm_col = f"{col}_norm_weight"
        # A+ selalu mengambil nilai MAX, A- selalu mengambil nilai MIN
        ideal_pos[norm_col] = df_result[norm_col].max()
        ideal_neg[norm_col] = df_result[norm_col].min()

    # 3. Jarak Euclidean (D+ dan D-)
    df_result['D_Plus'] = 0.0
    df_result['D_Minus'] = 0.0
    
    for col in criteria_config.keys():
        norm_col = f"{col}_norm_weight"
        df_result['D_Plus'] += (df_result[norm_col] - ideal_pos[norm_col])**2
        df_result['D_Minus'] += (df_result[norm_col] - ideal_neg[norm_col])**2
        
    df_result['D_Plus'] = np.sqrt(df_result['D_Plus'])
    df_result['D_Minus'] = np.sqrt(df_result['D_Minus'])

    # 4. Nilai Preferensi (Skor V)
    df_result['Skor_V'] = df_result['D_Minus'] / (df_result['D_Plus'] + df_result['D_Minus'])
    df_result['Skor_V'] = df_result['Skor_V'].fillna(0)

    # 5. Perankingan
    df_result['Rank'] = df_result['Skor_V'].rank(ascending=False, method='min')
    df_result = df_result.sort_values(by='Rank').reset_index(drop=True)
    
    return df_result, norm_weight_cols, ideal_pos, ideal_neg

from src.saw import calculate_saw
from src.topsis import calculate_topsis

def calculate_ensemble_average(df, criteria_config):
    # 1. Jalankan kedua mesin secara independen
    df_saw, _ = calculate_saw(df, criteria_config)
    df_topsis, _, _, _ = calculate_topsis(df, criteria_config)
    
    # 2. Ambil hanya kolom Urutan Asli dan Skor V dari masing-masing hasil
    # Kita gunakan 'Urutan_Asli' sebagai kunci penghubung (Primary Key pengganti VLOOKUP)
    saw_scores = df_saw[['Urutan_Asli', 'Skor_V']].rename(columns={'Skor_V': 'Skor_SAW'})
    topsis_scores = df_topsis[['Urutan_Asli', 'Skor_V']].rename(columns={'Skor_V': 'Skor_TOPSIS'})
    
    # 3. Gabungkan (Merge/Join) ke dataframe asli berdasarkan Urutan_Asli
    df_result = df.copy()
    df_result['Urutan_Asli'] = df_result.index + 1
    
    df_result = pd.merge(df_result, saw_scores, on='Urutan_Asli')
    df_result = pd.merge(df_result, topsis_scores, on='Urutan_Asli')
    
    # 4. Hitung Rata-rata (Hybrid Excel Method)
    df_result['Skor_Akhir_Hybrid'] = (df_result['Skor_SAW'] + df_result['Skor_TOPSIS']) / 2
    
    # 5. Perankingan Ulang
    df_result['Rank'] = df_result['Skor_Akhir_Hybrid'].rank(ascending=False, method='min')
    df_result = df_result.sort_values(by='Rank').reset_index(drop=True)
    
    return df_result