import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

def get_similar_laptops(df, target_index, criteria_cols, top_n=5):
    """
    Mencari laptop alternatif menggunakan Cosine Similarity.
    """
    # 1. Ekstraksi fitur yang dipilih user
    df_features = df[criteria_cols].copy()
    
    for col in criteria_cols:
        df_features[col] = pd.to_numeric(df_features[col], errors='coerce').fillna(0)
        
    # 2. Normalisasi Min-Max (SANGAT KRUSIAL)
    # Cosine Similarity akan buta jika Harga (Ribuan) disandingkan dengan CPU (Satuan GHz).
    # MinMaxScaler akan menekan semua nilai ke rentang 0-1 agar adil.
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(df_features)
    
    # 3. Menghitung Cosine Similarity
    # Ambil vektor laptop target (baris yang dipilih user), ubah formatnya ke 2D array
    target_vector = scaled_features[target_index].reshape(1, -1)
    
    # Hitung kemiripan target terhadap SEMUA laptop di dataset sekaligus (Matriks Operasi Cepat)
    sim_scores = cosine_similarity(target_vector, scaled_features).flatten()
    
    # 4. Injeksi skor ke Dataframe hasil
    df_result = df.copy()
    df_result['Urutan_Asli'] = df_result.index + 1
    df_result['Similarity_Score'] = sim_scores
    df_result['Tingkat_Kemiripan'] = (sim_scores * 100).round(2).astype(str) + " %"
    
    # 5. Filter & Sortir
    # Buang laptop target itu sendiri (karena kemiripannya pasti 100%)
    df_result = df_result.drop(index=target_index)
    
    # Urutkan dari yang paling mirip, ambil Top N
    df_similar = df_result.sort_values(by='Similarity_Score', ascending=False).head(top_n)
    
    return df_similar