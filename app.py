import streamlit as st
import numpy as np
import pandas as pd
import math
import itertools 
from src.ahp import calculate_ahp_weights 
from src.saw import calculate_saw
from src.topsis import calculate_topsis
from src.hybrid import calculate_hybrid_saw_topsis, calculate_ensemble_average
from src.ml_clustering import apply_kmeans_clustering
from src.recommender import get_similar_laptops
from src.vfm_predictor import detect_value_for_money

st.set_page_config(page_title="DSS Laptop Recommender", layout="wide")
st.title("Sistem Pendukung Keputusan: Pemilihan Laptop")

# -----------------------------------------
# 1. UPLOAD & PREVIEW DATASET
# -----------------------------------------
st.sidebar.header("📁 1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload file CSV", type=['csv'])

if uploaded_file:
    df_raw = pd.read_csv(uploaded_file)
    
    st.subheader("A. Preview Data Asli (15 Baris Pertama)")
    st.dataframe(df_raw.head(15), use_container_width=True)

    # -----------------------------------------
    # 2. PEMILIHAN KRITERIA & AUTO-ENCODE
    # -----------------------------------------
    st.sidebar.header("⚙️ 2. Pengaturan Kriteria")
    all_columns = df_raw.columns.tolist()
    
    selected_criteria = st.sidebar.multiselect(
        "Pilih kriteria yang akan digunakan:",
        options=all_columns
    )

    if selected_criteria:
        df_processed = df_raw.copy()
        encoded_cols = []
        
        # 1. Definisikan Kamus Ordinal (Sesuai Rumus IFS Excel Anda)
        map_primary = {"SSD": 4, "Hybrid": 3, "Flash Storage": 2, "HDD": 1}
        map_secondary = {"SSD": 4, "Hybrid": 3, "HDD": 1, "No": 0}
        map_yesno = {"Yes": 1, "No": 0}

        for col in selected_criteria:
            # Deteksi jika kolom berisi teks (object)
            if df_processed[col].dtype == 'object':
                
                if col == 'PrimaryStorageType':
                    # Gunakan map(), dan berikan nilai 0 jika ada teks yang tidak dikenali/kosong
                    df_processed[col] = df_processed[col].map(map_primary).fillna(0)
                    encoded_cols.append(col)
                    
                elif col == 'SecondaryStorageType':
                    df_processed[col] = df_processed[col].map(map_secondary).fillna(0)
                    encoded_cols.append(col)
                    
                elif col in ['Touchscreen', 'IPSpanel', 'RetinaDisplay']:
                    df_processed[col] = df_processed[col].str.strip().map(map_yesno).fillna(0)
                    encoded_cols.append(col)
                    
                else:
                    # Fallback untuk kolom teks lain yang belum didefinisikan kamusnya
                    df_processed[col] = pd.factorize(df_processed[col])[0]
                    encoded_cols.append(col + " (Auto-Random)")
                
        if encoded_cols:
            st.info(f"🔄 **Ordinal Encode Aktif:** Logika kasta (SSD > HDD dll) telah diterapkan pada kolom: `{', '.join(encoded_cols)}`")

        # -----------------------------------------
        # 3. PILIH MESIN KEPUTUSAN
        # -----------------------------------------
        st.sidebar.header("🧠 3. Mesin Keputusan")
        metode = st.sidebar.selectbox("Pilih Metode:", ["SAW", "TOPSIS", "Hybrid", "SAW + AHP", "SAW + ML (K-Means Clustering)", "Cari Alternatif (Cosine Similarity)", "Deteksi Value for Money (AI Regression)"])

        if metode == "SAW":
            # -----------------------------------------
            # 4. PENGATURAN COST/BENEFIT & BOBOT
            # -----------------------------------------
            st.subheader("B. Konfigurasi Kriteria (Cost/Benefit & Bobot)")
            
            # Pilihan metode pembobotan
            weight_mode = st.radio("Metode Pembobotan:", ["Otomatis (Dibagi Rata)", "Manual"], horizontal=True)
            
            # Set default bobot
            num_criteria = len(selected_criteria)
            default_weight = 1.0 / num_criteria if weight_mode == "Otomatis (Dibagi Rata)" else 0.0
            
            # Buat DataFrame khusus untuk UI Konfigurasi
            config_df = pd.DataFrame({
                "Kriteria": selected_criteria,
                "Tipe": ["Benefit"] * num_criteria,
                "Bobot": [default_weight] * num_criteria
            })

            st.write("Silakan atur Tipe (Benefit/Cost) dan Bobot di tabel bawah ini:")
            
            # Tampilkan tabel yang bisa diedit user
            edited_config = st.data_editor(
                config_df,
                column_config={
                    "Tipe": st.column_config.SelectboxColumn("Tipe Kriteria", options=["Benefit", "Cost"], required=True),
                    "Bobot": st.column_config.NumberColumn("Bobot", min_value=0.0, max_value=1.0, step=0.05, format="%.3f", disabled=(weight_mode == "Otomatis (Dibagi Rata)"))
                },
                hide_index=True,
                use_container_width=True
            )

            # -----------------------------------------
            # 5. VALIDASI BOBOT & EKSEKUSI
            # -----------------------------------------
            total_bobot = edited_config['Bobot'].sum()
            
            # Gunakan math.isclose untuk menghindari error presisi desimal (misal 0.99999)
            is_valid_weight = math.isclose(total_bobot, 1.0, rel_tol=1e-4)

            if not is_valid_weight:
                st.error(f"⚠️ **Peringatan:** Total bobot saat ini adalah **{total_bobot:.3f}**. Total bobot wajib bernilai **1.0** (100%) sebelum dapat melakukan perankingan.")
            else:
                st.success(f"✅ Total bobot valid (**{total_bobot:.1f}**). Sistem siap mengeksekusi perankingan.")
                
                if st.button("🚀 Jalankan Analisis SAW", type="primary"):
                    # Susun dictionary konfigurasi untuk dikirim ke src/saw.py
                    criteria_dict = {}
                    for _, row in edited_config.iterrows():
                        criteria_dict[row['Kriteria']] = {'type': row['Tipe'], 'weight': row['Bobot']}
                    
                    with st.spinner("Menghitung Matriks SAW..."):
                        # Panggil mesin SAW
                        result_df, norm_cols = calculate_saw(df_processed, criteria_dict)
                        
                        st.subheader("🏆 C. Hasil Perankingan SAW")
                        
                        tab1, tab2 = st.tabs(["Tabel Peringkat Final", "Matriks Normalisasi (Debug)"])
                        
                        with tab1:
                            show_cols = [
                                result_df.columns[0], 
                                result_df.columns[1], 
                                'Urutan_Asli', 
                                'Rank', 
                                'Skor_V'
                            ] + selected_criteria
                            
                            st.dataframe(result_df[show_cols], use_container_width=True, hide_index=True)
                            
                        with tab2:
                            debug_cols = [result_df.columns[0], result_df.columns[1]] + norm_cols
                            st.dataframe(result_df[debug_cols], use_container_width=True, hide_index=True)

        elif metode == "TOPSIS":
            st.subheader("B. Konfigurasi Kriteria TOPSIS (Cost/Benefit & Bobot)")
            
            weight_mode = st.radio("Metode Pembobotan:", ["Otomatis (Dibagi Rata)", "Manual"], horizontal=True, key="topsis_radio")
            num_criteria = len(selected_criteria)
            default_weight = 1.0 / num_criteria if weight_mode == "Otomatis (Dibagi Rata)" else 0.0
            
            config_df = pd.DataFrame({
                "Kriteria": selected_criteria,
                "Tipe": ["Benefit"] * num_criteria,
                "Bobot": [default_weight] * num_criteria
            })

            st.write("Atur parameter untuk mesin TOPSIS:")
            edited_config = st.data_editor(
                config_df,
                column_config={
                    "Tipe": st.column_config.SelectboxColumn("Tipe", options=["Benefit", "Cost"], required=True),
                    "Bobot": st.column_config.NumberColumn("Bobot", min_value=0.0, max_value=1.0, step=0.05, format="%.3f", disabled=(weight_mode == "Otomatis (Dibagi Rata)"))
                },
                hide_index=True, use_container_width=True, key="topsis_editor"
            )

            total_bobot = edited_config['Bobot'].sum()
            if not math.isclose(total_bobot, 1.0, rel_tol=1e-4):
                st.error(f"⚠️ Total bobot: **{total_bobot:.3f}**. Wajib bernilai **1.0**.")
            else:
                st.success("✅ Total bobot valid. Sistem TOPSIS siap dijalankan.")
                
                if st.button("🚀 Jalankan Analisis TOPSIS", type="primary"):
                    criteria_dict = {row['Kriteria']: {'type': row['Tipe'], 'weight': row['Bobot']} for _, row in edited_config.iterrows()}
                    
                    with st.spinner("Menghitung Jarak Euclidean A+ dan A-..."):
                        # Tangkap 4 output dari backend (termasuk ideal_pos dan ideal_neg)
                        result_df, norm_cols, ideal_pos, ideal_neg = calculate_topsis(df_processed, criteria_dict)
                        
                        st.subheader("🏆 C. Hasil Perankingan TOPSIS")
                        
                        # --- MODUL PENJELASAN MATEMATIS & CONTOH ---
                        with st.expander("📚 Lihat Penjelasan Matematis & Contoh Perhitungan TOPSIS", expanded=True):
                            
                            st.markdown("#### 1. Solusi Ideal Positif ($A^+$) dan Negatif ($A^-$)")
                            st.markdown("Sistem mencari titik kesempurnaan ($A^+$) dan titik terburuk ($A^-$) dari matriks yang sudah dinormalisasi dan dibobot. Untuk kriteria *Benefit*, $A^+$ adalah nilai **Maksimal**. Untuk kriteria *Cost*, $A^+$ adalah nilai **Minimal**.")
                            
                            # Tampilkan tabel A+ dan A-
                            ideal_df = pd.DataFrame([ideal_pos, ideal_neg], index=["A+ (Ideal Positif)", "A- (Ideal Negatif)"])
                            st.dataframe(ideal_df, use_container_width=True)
                            
                            st.divider()
                            
                            st.markdown("#### 2. Jarak ke Solusi Ideal ($D^+$ dan $D^-$)")
                            st.markdown("Menghitung jarak spasial Euclidean setiap laptop ke titik $A^+$ dan $A^-$. Rumus:")
                            # Render rumus matematika dengan LaTeX
                            st.latex(r"D_i^+ = \sqrt{\sum_{j=1}^{n} (y_{ij} - A_j^+)^2} \quad \text{dan} \quad D_i^- = \sqrt{\sum_{j=1}^{n} (y_{ij} - A_j^-)^2}")
                            st.markdown("💡 *Contoh perhitungan pada 3 Peringkat Teratas:*")
                            
                            # Ambil 3 data teratas sebagai contoh
                            example_dist = result_df[[result_df.columns[1], 'D_Plus', 'D_Minus']].head(3)
                            st.dataframe(example_dist, hide_index=True)
                            
                            st.divider()
                            
                            st.markdown("#### 3. Nilai Preferensi / Skor Akhir ($V$)")
                            st.markdown("Menghitung kedekatan relatif setiap laptop terhadap solusi ideal. Semakin mendekati 1, semakin baik laptop tersebut. Rumus:")
                            st.latex(r"V_i = \frac{D_i^-}{D_i^+ + D_i^-}")
                            st.markdown("💡 *Contoh perhitungan Skor V pada 3 Peringkat Teratas:*")
                            
                            example_v = result_df[[result_df.columns[1], 'D_Plus', 'D_Minus', 'Skor_V']].head(3)
                            st.dataframe(example_v, hide_index=True)
                        
                        # --- TABEL HASIL FINAL SEPERTI BIASA ---
                        tab1, tab2, tab3 = st.tabs(["Tabel Peringkat Final", "Jarak Solusi (D+ & D-)", "Matriks Ternormalisasi"])
                        
                        with tab1:
                            show_cols = [result_df.columns[0], result_df.columns[1], 'Urutan_Asli', 'Rank', 'Skor_V'] + selected_criteria
                            st.dataframe(result_df[show_cols], use_container_width=True, hide_index=True)
                            
                        with tab2:
                            st.write("Semakin kecil **D+** (mendekati ideal) dan semakin besar **D-** (menjauhi buruk), semakin tinggi peringkat laptop tersebut.")
                            dist_cols = [result_df.columns[0], result_df.columns[1], 'Urutan_Asli', 'D_Plus', 'D_Minus', 'Skor_V']
                            st.dataframe(result_df[dist_cols], use_container_width=True, hide_index=True)
                            
                        with tab3:
                            debug_cols = [result_df.columns[0], result_df.columns[1]] + norm_cols
                            st.dataframe(result_df[debug_cols], use_container_width=True, hide_index=True)

        elif metode == "Hybrid":
            st.subheader("B. Konfigurasi Kriteria Hybrid (Cost/Benefit & Bobot)")
            
            weight_mode = st.radio("Metode Pembobotan:", ["Otomatis (Dibagi Rata)", "Manual"], horizontal=True, key="hybrid_radio")
            num_criteria = len(selected_criteria)
            default_weight = 1.0 / num_criteria if weight_mode == "Otomatis (Dibagi Rata)" else 0.0
            
            config_df = pd.DataFrame({
                "Kriteria": selected_criteria,
                "Tipe": ["Benefit"] * num_criteria,
                "Bobot": [default_weight] * num_criteria
            })

            st.write("Atur parameter untuk mesin Hybrid SAW + TOPSIS:")
            edited_config = st.data_editor(
                config_df,
                column_config={
                    "Tipe": st.column_config.SelectboxColumn("Tipe", options=["Benefit", "Cost"], required=True),
                    "Bobot": st.column_config.NumberColumn("Bobot", min_value=0.0, max_value=1.0, step=0.05, format="%.3f", disabled=(weight_mode == "Otomatis (Dibagi Rata)"))
                },
                hide_index=True, use_container_width=True, key="hybrid_editor"
            )

            total_bobot = edited_config['Bobot'].sum()
            if not math.isclose(total_bobot, 1.0, rel_tol=1e-4):
                st.error(f"⚠️ Total bobot: **{total_bobot:.3f}**. Wajib bernilai **1.0**.")
            else:
                st.success("✅ Total bobot valid. Sistem Hybrid siap dijalankan.")
                
                if st.button("🚀 Jalankan Analisis Hybrid", type="primary"):
                    criteria_dict = {row['Kriteria']: {'type': row['Tipe'], 'weight': row['Bobot']} for _, row in edited_config.iterrows()}
                    
                    with st.spinner("Menghitung komputasi Ensemble dan Arsitektur Hybrid..."):
                        # 1. Memanggil kedua mesin sekaligus di latar belakang
                        result_hybrid, norm_cols, ideal_pos, ideal_neg = calculate_hybrid_saw_topsis(df_processed, criteria_dict)
                        result_ensemble = calculate_ensemble_average(df_processed, criteria_dict)
                        
                        st.subheader("🏆 C. Hasil Komparasi Hybrid (Ensemble vs Algoritma)")
                        
                        # 2. Membuat 2 Tab Utama
                        main_tab1, main_tab2 = st.tabs(["📊 1. Ensemble (Rata-rata SAW & TOPSIS)", "🧬 2. Algoritma Hybrid (SAW -> TOPSIS)"])
                        
                        # ==========================================
                        # TAB UTAMA 1: ENSEMBLE (Cara Excel)
                        # ==========================================
                        with main_tab1:
                            st.markdown("#### Metode Ensemble (Voting)")
                            st.markdown("Metode ini menjalankan algoritma SAW dan TOPSIS secara terpisah dari awal hingga akhir, kemudian merata-ratakan skor akhir ($V$) dari keduanya. Metode ini menyeimbangkan bias dari masing-masing algoritma murni.")
                            
                            show_cols_ens = [result_ensemble.columns[0], result_ensemble.columns[1], 'Urutan_Asli', 'Rank', 'Skor_Akhir_Hybrid', 'Skor_SAW', 'Skor_TOPSIS']
                            st.dataframe(result_ensemble[show_cols_ens], use_container_width=True, hide_index=True)

                        # ==========================================
                        # TAB UTAMA 2: ALGORITMA HYBRID (Estafet)
                        # ==========================================
                        with main_tab2:
                            # --- MODUL PENJELASAN MATEMATIS & CONTOH ---
                            with st.expander("📚 Lihat Penjelasan Matematis (Mengapa Hybrid Ini Cerdas?)", expanded=False):
                                
                                st.markdown("#### 1. Estafet Normalisasi SAW ke TOPSIS")
                                st.markdown("Normalisasi menggunakan rumus SAW (Min-Max) sehingga seluruh kriteria *Cost* dibalik nilainya. **Akibatnya, di matriks ternormalisasi ini, semakin besar nilai selalu berarti semakin baik.**")
                                
                                st.markdown("#### 2. Solusi Ideal Positif ($A^+$) dan Negatif ($A^-$)")
                                st.markdown("Karena semua matriks sudah diseragamkan di Fase SAW, maka mencari solusi ideal menjadi sangat absolut: $A^+$ murni mengambil nilai **Maksimal**, dan $A^-$ murni mengambil nilai **Minimal** dari seluruh kolom.")
                                
                                ideal_df = pd.DataFrame([ideal_pos, ideal_neg], index=["A+ (Ideal Positif)", "A- (Ideal Negatif)"])
                                st.dataframe(ideal_df, use_container_width=True)
                                
                                st.divider()
                                
                                st.markdown("#### 3. Nilai Preferensi / Skor Akhir ($V$)")
                                st.markdown("Menghitung kedekatan jarak spasial Euclidean ($D^+$ dan $D^-$) persis seperti TOPSIS murni.")
                                st.latex(r"V_i = \frac{D_i^-}{D_i^+ + D_i^-}")
                                st.markdown("💡 *Contoh perhitungan Skor V pada 3 Peringkat Teratas:*")
                                
                                example_v = result_hybrid[[result_hybrid.columns[1], 'D_Plus', 'D_Minus', 'Skor_V']].head(3)
                                st.dataframe(example_v, hide_index=True)
                            
                            # --- SUB-TAB UNTUK DETAIL ALGORITMA HYBRID ---
                            sub_tab1, sub_tab2, sub_tab3 = st.tabs(["Tabel Peringkat Final", "Jarak Solusi (D+ & D-)", "Matriks Ternormalisasi (SAW)"])
                            
                            with sub_tab1:
                                show_cols_hyb = [result_hybrid.columns[0], result_hybrid.columns[1], 'Urutan_Asli', 'Rank', 'Skor_V'] + selected_criteria
                                st.dataframe(result_hybrid[show_cols_hyb], use_container_width=True, hide_index=True)
                                
                            with sub_tab2:
                                st.write("Semakin kecil **D+** (mendekati ideal) dan semakin besar **D-** (menjauhi buruk), semakin tinggi peringkat laptop tersebut.")
                                dist_cols_hyb = [result_hybrid.columns[0], result_hybrid.columns[1], 'Urutan_Asli', 'D_Plus', 'D_Minus', 'Skor_V']
                                st.dataframe(result_hybrid[dist_cols_hyb], use_container_width=True, hide_index=True)
                                
                            with sub_tab3:
                                debug_cols_hyb = [result_hybrid.columns[0], result_hybrid.columns[1]] + norm_cols
                                st.dataframe(result_hybrid[debug_cols_hyb], use_container_width=True, hide_index=True)

        elif metode == "SAW + AHP":
            st.subheader("B. Konfigurasi AHP (Analytic Hierarchy Process)")
            
            # 1. Tipe Kriteria
            st.write("#### 1. Tentukan Tipe Kriteria")
            type_df = pd.DataFrame({"Kriteria": selected_criteria, "Tipe": ["Benefit"] * len(selected_criteria)})
            edited_type = st.data_editor(
                type_df, 
                column_config={"Tipe": st.column_config.SelectboxColumn("Tipe", options=["Benefit", "Cost"], required=True)}, 
                hide_index=True, use_container_width=True
            )
            
            st.divider()
            
            # 2. Matriks Input Berpasangan
            st.write("#### 2. Matriks Perbandingan Kriteria")
            st.info("💡 **Tips UX:** Cukup isi nilai pada **segitiga kanan atas** (di atas diagonal angka 1). Anda bisa mengetik angka bulat (`3`, `5`) atau pecahan (`1/3`, `1/5`). Segitiga bawah akan diabaikan dan otomatis diganti dengan kebalikannya (1/x) oleh sistem.")
            
            # --- UBAH BAGIAN PEMBUATAN MATRIKS DEFAULT INI ---
            n = len(selected_criteria)
            matrix_data = []
            
            for i in range(n):
                row = []
                for j in range(n):
                    if i == j:
                        row.append("1 (Diagonal)")  # Kunci Visual Diagonal
                    elif i > j:
                        row.append("🔒 Auto")       # Kunci Visual Segitiga Bawah
                    else:
                        row.append("1")             # Area yang ditargetkan untuk diedit (Segitiga Atas)
                matrix_data.append(row)
                
            default_matrix = pd.DataFrame(
                matrix_data,
                index=selected_criteria, columns=selected_criteria
            )
            
            # Tampilkan data editor
            edited_matrix = st.data_editor(default_matrix, use_container_width=True, key="ahp_matrix_editor")
            # --------------------------------------------------
            
            if st.button("🚀 Hitung Bobot AHP & Jalankan SAW", type="primary"):
                # Fungsi internal untuk membaca string "1/3" menjadi float 0.3333
                def parse_ahp_val(val_str):
                    try:
                        val_str = str(val_str).strip()
                        if '/' in val_str:
                            num, den = val_str.split('/')
                            return float(num) / float(den)
                        return float(val_str)
                    except:
                        return 1.0 # Fallback jika user mengetik huruf aneh
                
                # Matriks kosong (float) untuk komputasi
                matrix_float = np.ones((n, n))
                
                # LOGIKA ESTAFET: Hanya baca segitiga atas
                for i in range(n):
                    for j in range(n):
                        if i < j: # Syarat mutlak segitiga atas
                            val = parse_ahp_val(edited_matrix.iloc[i, j])
                            matrix_float[i, j] = val
                            matrix_float[j, i] = 1.0 / val if val != 0 else 1.0 # Otomatis isi segitiga bawah!
                
                # Ubah ke DataFrame agar rapi masuk ke algoritma ahp.py
                final_matrix_df = pd.DataFrame(matrix_float, index=selected_criteria, columns=selected_criteria)
                
                with st.spinner("Mengevaluasi Consistency Ratio (CR)..."):
                    # Panggil mesin AHP yang kita buat sebelumnya
                    weights, cr, is_consistent, _ = calculate_ahp_weights(final_matrix_df)
                    
                    st.subheader("📊 Hasil Pembobotan AHP")
                    
                    # Status CR
                    if is_consistent:
                        st.success(f"✅ **Rasio Konsistensi (CR) = {cr:.3f}**. Penilaian Anda KONSISTEN (< 0.1). Bobot valid untuk dilanjutkan ke SAW.")
                    else:
                        st.error(f"❌ **Rasio Konsistensi (CR) = {cr:.3f}**. Penilaian TIDAK KONSISTEN (> 0.1). Secara akademis, matriks di atas harus direvisi. Namun sistem tetap melanjutkan perhitungan sebagai simulasi.")
                    
                    # Tampilkan Bobot
                    weight_display = pd.DataFrame(list(weights.items()), columns=["Kriteria", "Bobot AHP"])
                    weight_display['Bobot (%)'] = (weight_display['Bobot AHP'] * 100).round(2).astype(str) + "%"
                    st.dataframe(weight_display, hide_index=True)
                    
                    st.divider()
                    
                    # --- EKSEKUSI SAW ---
                    st.subheader("🏆 C. Hasil Perankingan (SAW + Bobot AHP)")
                    
                    criteria_dict = {}
                    for idx, row in edited_type.iterrows():
                        c_name = row['Kriteria']
                        criteria_dict[c_name] = {'type': row['Tipe'], 'weight': weights[c_name]}
                    
                    result_df, norm_cols = calculate_saw(df_processed, criteria_dict)
                    
                    tab1, tab2 = st.tabs(["Tabel Peringkat Final", "Auto-Generate Matriks AHP"])
                    
                    with tab1:
                        show_cols = [result_df.columns[0], result_df.columns[1], 'Urutan_Asli', 'Rank', 'Skor_V'] + selected_criteria
                        st.dataframe(result_df[show_cols], use_container_width=True, hide_index=True)
                        
                    with tab2:
                        st.write("Ini adalah matriks matematis murni hasil pembacaan segitiga atas Anda. Segitiga bawah otomatis diisi dengan kebalikan nilai (1/x).")
                        # Tampilkan matriks akhir yang sudah dirapikan angkanya
                        st.dataframe(final_matrix_df.style.format("{:.3f}"), use_container_width=True)

        elif metode == "SAW + ML (K-Means Clustering)":
            st.subheader("B. Konfigurasi SAW + Machine Learning")
            
            st.write("#### 1. Atur Bobot SAW & Latih Model AI")
            st.markdown("Model **K-Means** akan membagi dataset menjadi 3 segmentasi pasar secara otomatis berdasarkan kemiripan spesifikasi. Kemudian, **SAW** akan merangking laptop di dalam segmentasi yang Anda pilih.")
            
            # --- UI Bobot SAW (Sama persis seperti SAW biasa) ---
            weight_mode = st.radio("Metode Pembobotan:", ["Otomatis (Dibagi Rata)", "Manual"], horizontal=True, key="ml_radio")
            num_criteria = len(selected_criteria)
            default_weight = 1.0 / num_criteria if weight_mode == "Otomatis (Dibagi Rata)" else 0.0
            
            config_df = pd.DataFrame({
                "Kriteria": selected_criteria,
                "Tipe": ["Benefit"] * num_criteria,
                "Bobot": [default_weight] * num_criteria
            })

            edited_config = st.data_editor(
                config_df,
                column_config={
                    "Tipe": st.column_config.SelectboxColumn("Tipe", options=["Benefit", "Cost"], required=True),
                    "Bobot": st.column_config.NumberColumn("Bobot", min_value=0.0, max_value=1.0, step=0.05, format="%.3f", disabled=(weight_mode == "Otomatis (Dibagi Rata)"))
                },
                hide_index=True, use_container_width=True, key="ml_editor"
            )
            
            total_bobot = edited_config['Bobot'].sum()
            if not math.isclose(total_bobot, 1.0, rel_tol=1e-4):
                st.error(f"⚠️ Total bobot SAW: **{total_bobot:.3f}**. Wajib bernilai **1.0**.")
            else:
                st.success("✅ Parameter valid. Siap melatih model.")
                
                if st.button("🤖 Latih Model K-Means & Filter Klaster", type="primary"):
                    with st.spinner("Memproses Standardisasi Z-Score dan melatih K-Means (K=3)..."):
                        # 1. Eksekusi Clustering ke seluruh dataset
                        df_clustered = apply_kmeans_clustering(df_processed, selected_criteria, n_clusters=3)
                        
                        # Simpan hasil clustering ke session_state agar tidak hilang saat dropdown diganti
                        st.session_state['clustered_data'] = df_clustered
                        st.session_state['ml_criteria'] = {row['Kriteria']: {'type': row['Tipe'], 'weight': row['Bobot']} for _, row in edited_config.iterrows()}

            st.divider()
            
            # 2. UI Pilihan Segmentasi (Muncul setelah tombol dilatih)
            if 'clustered_data' in st.session_state:
                st.write("#### 2. Pilih Segmentasi Pasar")
                df_clustered = st.session_state['clustered_data']
                
                # Tampilkan metrik distribusi klaster
                kategori_counts = df_clustered['Kategori_ML'].value_counts()
                
                col1, col2, col3 = st.columns(3)
                col1.metric("🖥️ Entry-Level", f"{kategori_counts.get('Entry-Level (Budget)', 0)} Laptop")
                col2.metric("💼 Mid-Range", f"{kategori_counts.get('Mid-Range (Menengah)', 0)} Laptop")
                col3.metric("🚀 High-End", f"{kategori_counts.get('High-End (Premium)', 0)} Laptop")
                
                # Dropdown untuk memfilter dan meranking
                target_cluster = st.selectbox("Pilih klaster untuk dilakukan perankingan SAW:", 
                                            ["Entry-Level (Budget)", "Mid-Range (Menengah)", "High-End (Premium)"])
                
                if st.button("🏆 Jalankan Perankingan SAW pada Segmentasi Ini"):
                    with st.spinner(f"Menjalankan algoritma SAW khusus untuk area {target_cluster}..."):
                        # Filter dataset hanya untuk klaster yang dipilih
                        df_target = df_clustered[df_clustered['Kategori_ML'] == target_cluster].copy()
                        
                        # Reset urutan asli agar nyambung dengan SAW
                        criteria_dict = st.session_state['ml_criteria']
                        
                        # Eksekusi SAW HANYA pada data yang sudah difilter
                        result_df, norm_cols = calculate_saw(df_target, criteria_dict)
                        
                        st.subheader(f"Hasil SAW Khusus Kategori: {target_cluster}")
                        
                        tab1, tab2 = st.tabs(["Tabel Peringkat Klaster", "Distribusi Harga Klaster"])
                        with tab1:
                            # Masukkan kolom Kategori_ML agar user yakin ini hasil filter
                            show_cols = [result_df.columns[0], result_df.columns[1], 'Urutan_Asli', 'Kategori_ML', 'Rank', 'Skor_V'] + selected_criteria
                            st.dataframe(result_df[show_cols], use_container_width=True, hide_index=True)
                            
                        with tab2:
                            st.write(f"Menampilkan 10 sampel data dari klaster **{target_cluster}** sebelum diranking:")
                            st.dataframe(df_target[[result_df.columns[1]] + selected_criteria].head(10), hide_index=True)

        elif metode == "Cari Alternatif (Cosine Similarity)":
            st.subheader("B. Mesin Rekomendasi (Content-Based Filtering)")
            st.markdown("Algoritma **Cosine Similarity** akan mengukur sudut kedekatan spasial antar laptop berdasarkan kriteria yang Anda pilih. Sangat cocok untuk mencari *'Laptop kembaran yang mungkin harganya lebih murah'*!")
            
            # 1. Pilih Laptop Target (Filter Bertingkat)
            st.write("#### 1. Pilih Laptop Impian Anda")
            
            col_company = df_raw.columns[0] # Asumsi kolom 0 adalah Company (Merek)
            col_product = df_raw.columns[1] # Asumsi kolom 1 adalah Product (Model)
            
            # Membagi layar menjadi 2 kolom agar rapi
            col1, col2 = st.columns(2)
            
            with col1:
                # Dropdown 1: Pilih Merek
                companies = sorted(df_raw[col_company].astype(str).unique())
                selected_company = st.selectbox("🏢 1. Pilih Merek (Brand):", companies)
                
            with col2:
                # Filter dataset HANYA untuk merek yang dipilih
                df_filtered = df_raw[df_raw[col_company] == selected_company]
                
                # Buat dictionary penyambung: {Index_Asli: "Nama Laptop"}
                laptop_options = {idx: f"[{idx + 1}] {row[col_product]}" for idx, row in df_filtered.iterrows()}
                
                # Dropdown 2: Pilih Model (format_func menyembunyikan Index_Asli di balik layar)
                target_index = st.selectbox(
                    "💻 2. Pilih Model Laptop:", 
                    options=list(laptop_options.keys()), 
                    format_func=lambda x: laptop_options[x]
                )
            
            target_name = df_raw.iloc[target_index][col_product]
            
            # Tampilkan spek asli si target sebagai perbandingan
            st.write(f"**Spesifikasi Target Referensi:** `{selected_company} - {target_name}`")
            show_target_cols = [col_company, col_product] + selected_criteria
            st.dataframe(df_processed.iloc[[target_index]][show_target_cols], hide_index=True)
            
            st.divider()
            
            # 2. Konfigurasi Pencarian
            st.write("#### 2. Cari Kembarannya")
            top_n = st.slider("Jumlah alternatif yang ingin ditampilkan:", min_value=1, max_value=20, value=5)
            
            if st.button("🔍 Temukan Alternatif Serupa", type="primary"):
                with st.spinner(f"Memindai ruang multi-dimensi untuk mencari kembaran {target_name}..."):
                    # Eksekusi Cosine Similarity
                    df_similar = get_similar_laptops(df_processed, target_index, selected_criteria, top_n)
                    
                    st.subheader(f"🎯 Top {top_n} Alternatif Paling Mirip")
                    st.info("💡 **Tips Membaca:** Semakin tinggi persentase **Tingkat Kemiripan**, semakin identik DNA spesifikasi laptop tersebut dengan target Anda.")
                    
                    # Tampilkan hasilnya
                    show_sim_cols = [df_similar.columns[0], df_similar.columns[1], 'Urutan_Asli', 'Tingkat_Kemiripan'] + selected_criteria
                    st.dataframe(df_similar[show_sim_cols], use_container_width=True, hide_index=True)

        elif metode == "Deteksi Value for Money (AI Regression)":
            st.subheader("B. Analisis Harga Pasar (Random Forest Regression)")
            st.markdown("Mesin *Machine Learning* akan mempelajari pola harga 1200+ laptop berdasarkan spesifikasinya untuk memprediksi **Harga Wajar**. Kita akan memburu laptop tipe *Hidden Gem* (Spesifikasi Dewa, Harga Kaki Lima)!")
            
            st.write("#### 1. Konfigurasi Variabel AI")
            
            # Kita perlu memisahkan mana yang Fitur (X) dan mana yang Target Harga (Y)
            col_target = st.selectbox("Pilih Kolom Target (Harga):", options=df_raw.columns, index=list(df_raw.columns).index('Prices_euros') if 'Prices_euros' in df_raw.columns else 0)
            
            # Fitur adalah semua selected_criteria KECUALI kolom harga itu sendiri
            features_x = [col for col in selected_criteria if col != col_target]
            
            st.write(f"**Fitur Prediktor (X):** `{', '.join(features_x)}`")
            st.write(f"**Target Prediksi (Y):** `{col_target}`")
            
            if len(features_x) < 2:
                st.warning("⚠️ Masukkan minimal 2-3 kriteria spesifikasi (seperti RAM, CPU, Weight) di panel kiri agar AI bisa belajar dengan baik.")
            else:
                if st.button("🤖 Latih Model & Deteksi Harga Wajar", type="primary"):
                    with st.spinner("Membangun 100 Pohon Keputusan (Random Forest) untuk mempelajari harga pasar..."):
                        
                        df_vfm, metrics = detect_value_for_money(df_processed, feature_cols=features_x, target_col=col_target)
                        
                        if df_vfm is not None:
                            st.subheader("🎯 Hasil Deteksi *Hidden Gem*")
                            
                            # Tampilkan Metrik Akurasi Model
                            col1, col2 = st.columns(2)
                            col1.metric("Akurasi AI (R² Score)", f"{(metrics['r2'] * 100):.2f}%", help="100% berarti AI menebak harga dengan sempurna.")
                            col2.metric("Rata-rata Meleset (MAE)", f"€ {metrics['mae']:.2f}", help="Rata-rata toleransi kesalahan tebakan harga.")
                            
                            st.divider()
                            
                            # UI Tabs untuk membagi hasil
                            tab1, tab2 = st.tabs(["🔥 Top Best Buy (Paling Untung)", "❌ Top Overpriced (Paling Rugi)"])
                            
                            # Kolom yang ingin ditampilkan
                            show_cols = [df_vfm.columns[0], df_vfm.columns[1], 'Status_VFM', col_target, 'Harga_Prediksi_AI', 'Keuntungan_Pembeli (Euro)'] + features_x
                            
                            with tab1:
                                st.write("Berikut adalah laptop dengan harga jual jauh di bawah standar pasar (Sangat Layak Beli):")
                                # Menampilkan yang paling positif (Best Buy)
                                st.dataframe(df_vfm[df_vfm['Keuntungan_Pembeli (Euro)'] > 0][show_cols].head(15).style.format({
                                    col_target: "€ {:.2f}",
                                    'Harga_Prediksi_AI': "€ {:.2f}",
                                    'Keuntungan_Pembeli (Euro)': "€ {:.2f}"
                                }), use_container_width=True, hide_index=True)
                                
                            with tab2:
                                st.write("Berikut adalah laptop yang harganya terlalu mahal / Overpriced (Hanya jual Merek):")
                                # Menampilkan yang paling negatif (Overpriced), di-reverse agar yang paling minus di atas
                                st.dataframe(df_vfm[df_vfm['Keuntungan_Pembeli (Euro)'] < 0].sort_values(by='Keuntungan_Pembeli (Euro)')[show_cols].head(15).style.format({
                                    col_target: "€ {:.2f}",
                                    'Harga_Prediksi_AI': "€ {:.2f}",
                                    'Keuntungan_Pembeli (Euro)': "€ {:.2f}"
                                }), use_container_width=True, hide_index=True)
                        else:
                            st.error(metrics) # Menampilkan pesan error jika kolom target salah
else:
    st.info("👈 Silakan upload dataset CSV Anda di sidebar untuk memulai.")