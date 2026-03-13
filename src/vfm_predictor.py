import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def detect_value_for_money(df, feature_cols, target_col='Prices_euros'):
    """
    Melatih model Random Forest untuk memprediksi harga wajar dan mencari selisihnya.
    """
    df_result = df.copy()
    df_result['Urutan_Asli'] = df_result.index + 1
    
    # 1. Pastikan kolom target (Harga) ada
    if target_col not in df_result.columns:
        # Fallback jika nama kolom harga tidak baku
        return None, "Error: Kolom target harga tidak ditemukan di dataset."
        
    # 2. Persiapkan X (Fitur/Spesifikasi) dan Y (Target/Harga Asli)
    # Hapus baris yang harganya kosong/NaN
    df_clean = df_result.dropna(subset=[target_col]).copy()
    
    X = df_clean[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    y = pd.to_numeric(df_clean[target_col], errors='coerce').fillna(0)
    
    # 3. Latih Model AI (Random Forest)
    # Menggunakan 100 pohon keputusan (n_estimators)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # 4. Lakukan Prediksi Harga Wajar
    df_clean['Harga_Prediksi_AI'] = model.predict(X)
    
    # 5. Hitung Selisih (Value / Keuntungan Pembeli)
    # Delta = Harga Seharusnya (Prediksi) - Harga Toko (Asli)
    df_clean['Keuntungan_Pembeli (Euro)'] = df_clean['Harga_Prediksi_AI'] - df_clean[target_col]
    
    # 6. Kategorisasi Cerdas
    def categorize_vfm(delta):
        if delta > 300:
            return "🔥 Super Best Buy (Sangat Murah)"
        elif delta > 50:
            return "✅ Good Value (Murah)"
        elif delta >= -50:
            return "⚖️ Fair Price (Harga Wajar)"
        elif delta >= -300:
            return "⚠️ Overpriced (Agak Mahal)"
        else:
            return "❌ Scam/Luxury (Sangat Mahal)"
            
    df_clean['Status_VFM'] = df_clean['Keuntungan_Pembeli (Euro)'].apply(categorize_vfm)
    
    # 7. Hitung Akurasi Model (R-Squared & MAE)
    r2 = r2_score(y, df_clean['Harga_Prediksi_AI'])
    mae = mean_absolute_error(y, df_clean['Harga_Prediksi_AI'])
    metrics = {'r2': r2, 'mae': mae}
    
    # Urutkan dari yang memberikan "Keuntungan Pembeli" paling besar
    df_clean = df_clean.sort_values(by='Keuntungan_Pembeli (Euro)', ascending=False)
    
    return df_clean, metrics