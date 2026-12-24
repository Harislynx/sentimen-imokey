
import streamlit as st
import pandas as pd

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from components.aggrid import tampilkan_tabel

from utils.prediction_utils import (
    proses_prediksi,
    hitung_ringkasan_prediksi
)

# =====================================================
# HEADER
# =====================================================

st.title("🧠 Pelatihan Model")
st.caption(
    "Melatih model klasifikasi dan melakukan prediksi "
    "secara otomatis menggunakan data uji."
)
st.divider()

# =====================================================
# CEK TF-IDF
# =====================================================

if (
    "tfidf_data" not in st.session_state
    or not isinstance(st.session_state["tfidf_data"], dict)
):
    st.warning("Silakan lakukan TF-IDF terlebih dahulu.")
    st.stop()

tfidf = st.session_state["tfidf_data"]

required_keys = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "X_test_text"
]

missing_keys = [key for key in required_keys if key not in tfidf]

if missing_keys:
    st.error(
        "Data TF-IDF tidak lengkap: "
        + ", ".join(missing_keys)
    )
    st.stop()

# =====================================================
# AMBIL DATA
# =====================================================

X_train = tfidf["X_train"]
X_test = tfidf["X_test"]
y_train = tfidf["y_train"]
y_test = tfidf["y_test"]
review_test = tfidf["X_test_text"]

# =====================================================
# VALIDASI DATA
# =====================================================

if X_train.shape[0] != len(y_train):
    st.error("Jumlah X_train dan y_train tidak sesuai.")
    st.stop()

if X_test.shape[0] != len(y_test):
    st.error("Jumlah X_test dan y_test tidak sesuai.")
    st.stop()

if X_train.shape[1] != X_test.shape[1]:
    st.error("Jumlah fitur data latih dan data uji tidak sama.")
    st.stop()

if len(review_test) != X_test.shape[0]:
    st.error("Jumlah teks ulasan dan data uji tidak sesuai.")
    st.stop()

if X_train.shape[0] == 0 or X_test.shape[0] == 0:
    st.error("Data latih atau data uji kosong.")
    st.stop()

# =====================================================
# SESSION STATE
# =====================================================

if "training_selesai" not in st.session_state:
    st.session_state["training_selesai"] = False

if "trained_models" not in st.session_state:
    st.session_state["trained_models"] = {}

# =====================================================
# RINGKASAN DATASET
# =====================================================

col1, col2, col3 = st.columns(3)

col1.metric("Data Latih", X_train.shape[0])
col2.metric("Data Uji", X_test.shape[0])
col3.metric("Jumlah Fitur", X_train.shape[1])

st.markdown("---")

ringkasan = pd.DataFrame({
    "Keterangan": [
        "Jumlah Data Latih",
        "Jumlah Data Uji",
        "Jumlah Fitur",
        "Representasi Data"
    ],
    "Nilai": [
        X_train.shape[0],
        X_test.shape[0],
        X_train.shape[1],
        "Sparse Matrix (CSR)"
    ]
})

tampilkan_tabel(
    ringkasan,
    height=195,
    key="ringkasan_dataset_tfidf",
    compact=True
)

st.markdown("""
Dataset hasil pembobotan TF-IDF digunakan sebagai input
dalam proses pelatihan dan prediksi model klasifikasi.

Empat algoritma yang digunakan yaitu:

1. Naïve Bayes
2. Support Vector Machine
3. K-Nearest Neighbor
4. Decision Tree
""")

st.markdown("---")

# =====================================================
# TOMBOL PELATIHAN
# =====================================================

jalankan = st.button(
    "▶ Jalankan Pelatihan dan Prediksi",
    use_container_width=True
)

if jalankan:

    # Hapus hasil proses sebelumnya
    reset_keys = [
        "trained_models",
        "training_summary",
        "prediction_result",
        "evaluation_result",
        "classification_report",
        "confusion_matrix",
        "ranking_result",
        "evaluasi_selesai"
    ]

    for key in reset_keys:
        st.session_state.pop(key, None)

    st.session_state["training_selesai"] = False

    # =================================================
    # DEFINISI MODEL
    # =================================================

    models = {
        "Naïve Bayes": MultinomialNB(alpha=0.1),

        "Support Vector Machine": LinearSVC(
            random_state=30
        ),

        "K-Nearest Neighbor": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="cosine",
            algorithm="brute"
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=30
        )
    }

    hasil_model = {}
    status = st.empty()

    # =================================================
    # PROSES TRAINING
    # =================================================

    try:
        for nama, model in models.items():
            status.info(f"Melatih model **{nama}**...")

            model.fit(X_train, y_train)

            hasil_model[nama] = model

        st.session_state["trained_models"] = hasil_model

        training_df = pd.DataFrame({
            "Model": list(hasil_model.keys()),
            "Status": ["Berhasil"] * len(hasil_model)
        })

        st.session_state["training_summary"] = training_df

        # =============================================
        # PROSES PREDIKSI OTOMATIS
        # =============================================

        status.info("Melakukan prediksi pada seluruh data uji...")

        hasil = proses_prediksi(
            hasil_model,
            X_test,
            y_test,
            review_test
        )

        st.session_state["prediction_result"] = {
            "prediction": hasil["prediction"],
            "prediction_df": hasil["prediction_df"],
            "prediction_summary": hasil["prediction_summary"],
            "y_test": y_test,
            "X_test": X_test,
            "models": hasil_model
        }

        st.session_state["training_selesai"] = True

        status.success(
            "✅ Pelatihan dan prediksi seluruh model berhasil."
        )

    except Exception as e:
        status.empty()
        st.error(f"Terjadi kesalahan: {e}")
        st.stop()

# =====================================================
# CEK HASIL PROSES
# =====================================================

trained_models = st.session_state.get("trained_models")
prediction_result = st.session_state.get("prediction_result")

if (
    not isinstance(trained_models, dict)
    or len(trained_models) == 0
):
    st.info("Silakan jalankan pelatihan model terlebih dahulu.")
    st.stop()

if (
    not isinstance(prediction_result, dict)
    or not prediction_result.get("prediction")
):
    st.info("Hasil prediksi belum tersedia.")
    st.stop()

training_df = st.session_state["training_summary"]

prediction_df = prediction_result["prediction_df"]
prediction_summary = prediction_result["prediction_summary"]

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📑 Dataset",
    "⚙️ Proses Pelatihan",
    "🧠 Parameter Model",
    "📊 Hasil Prediksi",
    "✅ Model Siap Dievaluasi"
])

# =====================================================
# TAB 1 - DATASET
# =====================================================

with tab1:

    st.subheader("📑 Dataset Hasil TF-IDF")

    col1, col2, col3 = st.columns(3)

    col1.metric("Data Latih", X_train.shape[0])
    col2.metric("Data Uji", X_test.shape[0])
    col3.metric("Jumlah Fitur", X_train.shape[1])

    st.markdown("---")

    tampilkan_tabel(
        ringkasan,
        height=195,
        key="dataset_pelmod",
        compact=True
    )

    st.info("""
    Data latih digunakan untuk membangun model klasifikasi.
    Data uji digunakan untuk menghasilkan prediksi dan
    mengevaluasi kinerja masing-masing model.
    """)

# =====================================================
# TAB 2 - PROSES PELATIHAN
# =====================================================

with tab2:

    st.subheader("⚙️ Proses Pelatihan dan Prediksi")

    st.write("""
    Empat algoritma Machine Learning dilatih menggunakan
    data latih hasil TF-IDF. Model yang telah dilatih
    kemudian digunakan untuk memprediksi sentimen pada
    data uji tanpa melakukan pelatihan ulang.
    """)

    st.markdown("---")

    st.write("### Alur Proses")

    st.code("""
    Dataset TF-IDF
          ↓
       Data Latih
          ↓
    Pelatihan Model
          ↓
    ┌─────────────────────────────┐
    │ Naïve Bayes                 │
    │ Support Vector Machine      │
    │ K-Nearest Neighbor          │
    │ Decision Tree               │
    └─────────────────────────────┘
          ↓
      Model Terlatih
          ↓
       Data Uji
          ↓
       Prediksi
          ↓
     Hasil Prediksi
    """, language="text")

    st.markdown("---")

    tampilkan_tabel(
        training_df,
        height=195,
        key="training_process",
        compact=True
    )

    st.success("Seluruh model berhasil dilatih dan digunakan untuk prediksi.")

# =====================================================
# TAB 3 - PARAMETER MODEL
# =====================================================

with tab3:

    st.subheader("🧠 Parameter Model")

    st.write("""
    Parameter berikut merupakan konfigurasi algoritma
    yang digunakan dalam penelitian.
    """)

    st.markdown("---")

    st.markdown("### 1. Naïve Bayes")
    st.code("MultinomialNB(alpha=0.1)", language="python")

    st.markdown("### 2. Support Vector Machine")
    st.code(
        "LinearSVC(random_state=30)",
        language="python"
    )

    st.markdown("### 3. K-Nearest Neighbor")
    st.code("""
KNeighborsClassifier(
    n_neighbors=5,
    weights="distance",
    metric="cosine",
    algorithm="brute"
)
""", language="python")

    st.markdown("### 4. Decision Tree")
    st.code(
        "DecisionTreeClassifier(random_state=30)",
        language="python"
    )

    st.markdown("---")

    st.info("""
    Parameter model dibuat tetap selama eksperimen agar
    perbandingan antaralgoritma dilakukan secara konsisten.
    """)

# =====================================================
# TAB 4 - HASIL PREDIKSI
# =====================================================

with tab4:

    st.subheader("📊 Hasil Prediksi")

    st.write("""
    Hasil prediksi diperoleh dengan menggunakan model
    yang telah dilatih untuk mengklasifikasikan seluruh
    data uji ke dalam kelas sentimen.
    """)

    st.markdown("---")

    algoritma = st.selectbox(
        "Pilih Model",
        list(prediction_df.keys()),
        key="hasil_prediksi"
    )

    hasil_df = prediction_df[algoritma]

    benar, salah = hitung_ringkasan_prediksi(hasil_df)

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Data", len(hasil_df))
    col2.metric("Prediksi Benar", benar)
    col3.metric("Prediksi Salah", salah)

    st.markdown("---")

    tampilkan_tabel(
        hasil_df,
        height=450,
        key="hasil_prediksi_tabel",
        compact=True
    )

    st.markdown("---")

    st.write("### Ringkasan Prediksi")

    ringkasan_model = (
        prediction_summary[
            prediction_summary["Model"] == algoritma
        ]
        if "Model" in prediction_summary.columns
        else prediction_summary
    )

    tampilkan_tabel(
        ringkasan_model,
        height=150,
        key="ringkasan_hasil_prediksi",
        compact=True
    )

    csv = hasil_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        "📥 Download Hasil Prediksi",
        data=csv,
        file_name=f"prediksi_{algoritma}.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.info("""
    Hasil prediksi ini akan digunakan pada tahap Evaluasi Model
    untuk menghitung Accuracy, Precision, Recall, F1-Score,
    dan Confusion Matrix.
    """)

# =====================================================
# TAB 5 - SIAP EVALUASI
# =====================================================

with tab5:

    st.subheader("✅ Model Siap Dievaluasi")

    st.write("""
    Seluruh proses pelatihan dan prediksi telah selesai.

    Keempat model telah dilatih menggunakan data latih
    dan menghasilkan prediksi terhadap data uji.
    """)

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Naïve Bayes", "✅")
    col2.metric("SVM", "✅")
    col3.metric("KNN", "✅")
    col4.metric("Decision Tree", "✅")

    st.markdown("---")

    st.write("### Ringkasan Model")

    ringkasan_model = pd.DataFrame({
        "Model": list(trained_models.keys()),
        "Status": ["Prediksi Selesai"] * len(trained_models)
    })

    tampilkan_tabel(
        ringkasan_model,
        height=195,
        key="ringkasan_model_siap_evaluasi",
        compact=True
    )

    st.markdown("---")

    st.write("### Tahap Selanjutnya")

    st.write("""
    Hasil prediksi seluruh model telah tersimpan dan siap
    digunakan pada tahap Evaluasi Model.

    Evaluasi meliputi:

    1. Confusion Matrix
    2. Accuracy
    3. Macro Precision
    4. Macro Recall
    5. Macro F1-Score
    6. Classification Report
    7. Ranking Model
    8. Stratified 5-Fold Cross Validation
    """)

    st.success("✅ Seluruh model dan hasil prediksi siap dievaluasi.")
