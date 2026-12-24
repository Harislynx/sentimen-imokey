import streamlit as st
import pandas as pd
from components.aggrid import tampilkan_tabel

st.title("📂 Upload Dataset")
st.caption("Mengunggah dataset ulasan Shopee Brand IMOKEY sebagai data awal analisis sentimen.")
st.divider()

st.info("""
Tahap ini merupakan proses memasukkan dataset ulasan Shopee Brand IMOKEY yang akan digunakan pada seluruh tahapan analisis sentimen.
Dataset harus berformat **CSV (.csv)** dan minimal memiliki kolom:
1. **review** atau **comment** sebagai isi ulasan.
2. **rating** sebagai nilai penilaian pengguna.

Setelah dataset berhasil diunggah, data akan disimpan pada Session State sehingga dapat digunakan pada proses Cleaning, Preprocessing, Labeling, TF-IDF, Split Data, Training Model, hingga Evaluasi.
""")
st.write("Silakan upload dataset ulasan Shopee dalam format CSV.")

# =====================================================
# Inisialisasi Session State
# =====================================================

if "dataset" not in st.session_state:
    st.session_state.dataset = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

# =====================================================
# Upload Dataset
# =====================================================

uploaded_file = st.file_uploader("Pilih file CSV",type=["csv"],key=f"uploader_{st.session_state.upload_key}")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state.dataset = df
    st.session_state.filename = uploaded_file.name
    st.session_state.upload_selesai = True

# =====================================================
# Menampilkan Dataset
# =====================================================

if st.session_state.dataset is not None:
    df = st.session_state.dataset
    st.success("✅ Dataset berhasil disimpan.")

    col1, col2 = st.columns(2)
    col1.metric("Jumlah Data", len(df))
    col2.metric("Jumlah Kolom", len(df.columns))

    st.write("### Nama File")
    st.info(st.session_state.filename)
    st.write("### Preview Dataset")
    tampilkan_tabel(df, key="upload_dataset", height=420)
    st.write("### Informasi Dataset")

    info = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str),
        "Missing Value": df.isnull().sum().values
    })
    info = info[info["Kolom"] != "::auto_unique_id::"]
    tampilkan_tabel(info, height=229, key= "info_dataset", compact=True)
    
    st.divider()
    if st.button("🗑 Hapus Dataset", use_container_width=True):

        keys = [
            "dataset",
            "filename",
            "upload_selesai",

            "cleaning",
            "cleaning_result",
            "cleaning_info",

            "preprocessing",

            "labeling",
            "labeling_before_drop",
            "manual_correction",

            "split_data",

            "tfidf_data",

            "trained_models",

            "prediction_result",
            "prediction_summary",

            "evaluation_result",
            "confusion_matrix",
            "classification_report",
            "ranking_result",
            "evaluasi_selesai",

            "testing_result",
        ]

        for key in keys:
            st.session_state.pop(key, None)

        st.session_state.upload_key += 1
        st.rerun()