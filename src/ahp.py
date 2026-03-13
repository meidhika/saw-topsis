import numpy as np
import pandas as pd

def calculate_ahp_weights(matrix_df):
    """
    Menghitung bobot AHP dan Rasio Konsistensi (CR) dari matriks berpasangan.
    """
    criteria = matrix_df.columns.tolist()
    n = len(criteria)
    
    # Konversi ke numpy array matriks float
    matrix = matrix_df.values.astype(float)
    
    # 1. Normalisasi Matriks (dibagi jumlah kolom)
    col_sums = matrix.sum(axis=0)
    norm_matrix = matrix / col_sums
    
    # 2. Hitung Bobot Prioritas (Rata-rata baris dari matriks normalisasi)
    weights = norm_matrix.mean(axis=1)
    
    # 3. Menghitung Eigen Value Maksimum (Lambda Max)
    weighted_sum = np.dot(matrix, weights)
    lambda_max = (weighted_sum / weights).mean()
    
    # 4. Menghitung Consistency Index (CI)
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0
    
    # 5. Tabel Random Index (RI) standar Saaty
    ri_dict = {1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12, 
               6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    ri = ri_dict.get(n, 1.49) # Fallback ke 1.49 jika n > 10
    
    # 6. Menghitung Consistency Ratio (CR)
    cr = ci / ri if ri > 0 else 0
    is_consistent = cr <= 0.1
    
    # Kembalikan bobot dalam bentuk dictionary agar mudah dibaca oleh SAW
    weight_dict = {criteria[i]: weights[i] for i in range(n)}
    
    return weight_dict, cr, is_consistent, matrix_df