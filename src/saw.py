import pandas as pd

def calculate_saw(df, criteria_config):
    """
    Fungsi untuk menghitung SAW murni.
    """
    df_result = df.copy()
    df_result['Urutan_Asli'] = df_result.index + 1
    norm_columns = []
    
    # 1. Tahap Normalisasi
    for col, config in criteria_config.items():
        c_type = config['type']
        norm_col_name = f"{col}_norm"
        norm_columns.append(norm_col_name)
        
        # Pastikan data numerik
        df_result[col] = pd.to_numeric(df_result[col], errors='coerce').fillna(0)
        
        if c_type == 'Benefit':
            max_val = df_result[col].max()
            df_result[norm_col_name] = 0 if max_val == 0 else df_result[col] / max_val
        else: # Cost
            min_val = df_result[col].min()
            df_result[norm_col_name] = df_result.apply(
                lambda x: 0 if x[col] == 0 else min_val / x[col], axis=1
            )

    # 2. Tahap Pembobotan (Hitung Skor V)
    df_result['Skor_V'] = 0.0
    for col, config in criteria_config.items():
        weight = config['weight']
        norm_col_name = f"{col}_norm"
        df_result['Skor_V'] += df_result[norm_col_name] * weight

    # 3. Tahap Perankingan
    df_result['Rank'] = df_result['Skor_V'].rank(ascending=False, method='min')
    df_result = df_result.sort_values(by='Rank').reset_index(drop=True)
    
    return df_result, norm_columns