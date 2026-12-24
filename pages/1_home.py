import streamlit as st

# ======================================================
# Konfigurasi Halaman
# ======================================================

st.set_page_config(
    page_title="Analisis Sentimen Ulasan Shopee Brand IMOKEY",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================================
# Inisialisasi Session State
# ======================================================

session_keys = {
    "dataset": None,
    "filename": None,
    "cleaning": None,
    "preprocessing": None,
    "labeling": None,
    "labeling_before_drop": None,
    "manual_correction": False,
    "split_data": None,
    "tfidf_data": None,
    "trained_models": None,
    "prediction_result": None,
    "evaluation_result": None,
    "confusion_matrix": None,
    "classification_report": None,
    "ranking_result": None}

for key, value in session_keys.items():

    if key not in st.session_state:
        st.session_state[key] = value

# ======================================================
# Header
# ======================================================

st.title("📊 Analisis Sentimen Ulasan Shopee pada Brand IMOKEY")

st.markdown("""
Aplikasi ini merupakan implementasi dari penelitian skripsi yang bertujuan
menganalisis sentimen ulasan produk **Brand IMOKEY** pada marketplace
**Shopee** serta membandingkan performa beberapa algoritma klasifikasi.

Algoritma yang digunakan meliputi:

1. **Naïve Bayes**
2. **Support Vector Machine (SVM)**
3. **K-Nearest Neighbor (KNN)**
4. **Decision Tree**
""")

# ======================================================
# Tujuan
# ======================================================

st.markdown("## 🎯 Tujuan Implementasi")

st.markdown("""
Implementasi ini dibuat untuk:

1. Melakukan analisis sentimen terhadap ulasan produk Brand IMOKEY.
2. Mengolah data ulasan mulai dari proses **Cleaning** hingga **Testing Model**.
3. Membandingkan performa algoritma Naïve Bayes, Support Vector Machine (SVM),
   K-Nearest Neighbor (KNN), dan Decision Tree.
4. Menentukan algoritma yang memiliki performa terbaik berdasarkan
   **Accuracy, Precision, Recall, dan F1-Score**.
""")

# ======================================================
# Alur Sistem
# ======================================================

st.markdown("## ⚙️ Alur Implementasi")

st.markdown("""

1. 📂 **Upload Dataset**
2. 🧹 **Cleaning Data**
3. ⚙️ **Preprocessing**
4. 🏷️ **Labeling Sentimen**
5. ✂️ **Split Data**
6. 📊 **TF-IDF**
7. 🧠 **Training Model**
8. 📊 **Evaluasi Model**
9. 🧪 **Testing Model**

""")

# ======================================================
# Metrik Evaluasi
# ======================================================

st.markdown("## 📈 Metrik Evaluasi")

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
1. Confusion Matrix
2. Accuracy
3. Precision
4. Recall
5. F1-Score
""")


# ======================================================
# Petunjuk Penggunaan
# ======================================================

st.markdown("## 📖 Petunjuk Penggunaan")

st.info("""
1. Mulailah dari menu **Upload Dataset**.
2. Jalankan setiap proses secara berurutan sesuai menu pada sidebar.
3. Setelah seluruh model selesai dilatih, lakukan proses **Evaluasi Model**.
4. Gunakan menu **Testing Model** untuk menguji kalimat baru menggunakan model yang telah dilatih.
""")

# ======================================================
# Footer
# ======================================================

st.success(
    "✅ Sistem siap digunakan. Silakan pilih menu pada sidebar sebelah kiri untuk memulai proses analisis."
)