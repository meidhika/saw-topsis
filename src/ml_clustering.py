import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def apply_kmeans_clustering(df, criteria_cols, n_clusters=3):
    """
    Menerapkan K-Means Clustering untuk mengelompokkan laptop.
    """
    df_cluster = df.copy()
    
    # 1. Hanya gunakan kolom kriteria yang dipilih user untuk clustering
    df_features = df_cluster[criteria_cols].copy()
    
    # Pastikan numerik & tangani nilai kosong
    for col in criteria_cols:
        df_features[col] = pd.to_numeric(df_features[col], errors='coerce').fillna(0)
        
    # 2. Standardisasi Skala (Z-Score)
    # Sangat penting agar Harga (ribuan) tidak mendominasi RAM (puluhan) di dalam perhitungan jarak Euclidean K-Means
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_features)
    
    # 3. Latih Model K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_cluster['Cluster'] = kmeans.fit_predict(scaled_data)
    
    # 4. Pelabelan Cerdas (Heuristik)
    # Kita hitung rata-rata harga di setiap klaster untuk menentukan mana Entry, Mid, dan High
    if 'Prices_euros' in df_cluster.columns:
        price_col = 'Prices_euros'
    else:
        # Fallback jika nama kolom harga berbeda, kita gunakan rata-rata fitur pertama
        price_col = criteria_cols[0] 
        
    cluster_means = df_cluster.groupby('Cluster')[price_col].mean().sort_values()
    
    # Map index klaster ke label teks
    labels_map = {
        cluster_means.index[0]: "Entry-Level (Budget)",
        cluster_means.index[1]: "Mid-Range (Menengah)",
        cluster_means.index[2]: "High-End (Premium)"
    }
    
    df_cluster['Kategori_ML'] = df_cluster['Cluster'].map(labels_map)
    
    return df_cluster