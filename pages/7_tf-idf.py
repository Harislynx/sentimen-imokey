import streamlit as st
import pandas as pd

from components.aggrid import tampilkan_tabel
from components.charts import tampilkan_grafik_tfidf

from utils.tfidf_utils import (
    proses_tfidf,
    buat_ringkasan,
    buat_preview_matrix,
    buat_preview_matrix_transpose,
    buat_top_tfidf)

# ======================================================
# HEADER
# ======================================================

st.title("TF-IDF")
st.caption(
    "Mengubah data teks menjadi representasi numerik menggunakan "
    "Term Frequency–Inverse Document Frequency (TF-IDF).")
st.divider()


# ======================================================
# CEK SPLIT DATA
# ======================================================

split_data = st.session_state.get("split_data")
if not isinstance(split_data, dict):
    st.warning("Silakan lakukan Split Data terlebih dahulu.")
    st.stop()

required_keys = [
    "X_train_text",
    "X_test_text",
    "y_train",
    "y_test"]

if not all(key in split_data for key in required_keys):
    st.error(
        "Data Split belum lengkap. "
        "Silakan jalankan kembali proses Split Data.")
    st.stop()

# ======================================================
# AMBIL DATA SPLIT
# ======================================================

X_train_text = split_data["X_train_text"].reset_index(drop=True)
X_test_text = split_data["X_test_text"].reset_index(drop=True)
y_train = split_data["y_train"].reset_index(drop=True)
y_test = split_data["y_test"].reset_index(drop=True)

# ======================================================
# VALIDASI DATA
# ======================================================

if len(X_train_text) != len(y_train):
    st.error(
        "Jumlah data X_train dan y_train tidak sama. "
        "Silakan jalankan kembali Split Data.")
    st.stop()
if len(X_test_text) != len(y_test):
    st.error(
        "Jumlah data X_test dan y_test tidak sama. "
        "Silakan jalankan kembali Split Data.")
    st.stop()
if X_train_text.empty:
    st.error("Data latih kosong. TF-IDF tidak dapat dilakukan.")
    st.stop()
if X_test_text.empty:
    st.error("Data uji kosong. TF-IDF tidak dapat dilakukan.")
    st.stop()

# ======================================================
# CEK PERUBAHAN DATA SPLIT
# ======================================================
#
# Jika Split Data berubah, hasil TF-IDF lama harus dihapus.
# Ini mencegah hasil TF-IDF dari dataset sebelumnya digunakan.
# ======================================================

split_signature = (
    len(X_train_text),
    len(X_test_text),
    len(y_train),
    len(y_test),
    tuple(y_train.value_counts().sort_index().items()),
    tuple(y_test.value_counts().sort_index().items()))
previous_signature = st.session_state.get("tfidf_split_signature")

if (previous_signature is not None
    and previous_signature != split_signature):
    st.session_state.pop("tfidf_data", None)
    # Hapus hasil proses setelah TF-IDF
    for key in [
        "trained_models",
        "prediction_result",
        "prediction_summary_tabel",
        "evaluation_result",
        "classification_report",
        "confusion_matrix",
        "ranking_result",
        "evaluasi_selesai"]:
        st.session_state.pop(key, None)

# ======================================================
# STATUS TF-IDF
# ======================================================

tfidf_data = st.session_state.get("tfidf_data")
if isinstance(tfidf_data, dict):
    tfidf_selesai = True
    st.success("✅ Hasil TF-IDF ditemukan.")
else:
    tfidf_selesai = False
    st.info("Dataset Split Data berhasil ditemukan. Silakan jalankan TF-IDF.")

# ======================================================
# PREVIEW DATA
# ======================================================

preview = pd.DataFrame({"review_stemming": X_train_text, "Sentiment": y_train})
st.write("### Preview Data Latih")
tampilkan_tabel(preview, height=420, key="tfidf_preview")
st.divider()

# ======================================================
# TOMBOL
# ======================================================

jalankan = st.button("▶ Jalankan TF-IDF", use_container_width=True)
if jalankan:
    tfidf_selesai = True

# ==================================================
# PROSES TF-IDF
# ======================================================

if tfidf_selesai:

    # ==================================================
    # TRAINING TF-IDF HANYA SEKALI
    # ==================================================

    if not isinstance(st.session_state.get("tfidf_data"), dict):
        status = st.empty()
        status.info("Melakukan pembobotan TF-IDF...")
        try:
            hasil = proses_tfidf(X_train_text, X_test_text)

            vectorizer = hasil["vectorizer"]
            X_train = hasil["X_train"]
            X_test = hasil["X_test"]
            vocabulary = hasil["vocabulary"]
            feature_names = hasil["feature_names"]

            # ==========================================
            # VALIDASI
            # ==========================================

            if X_train.shape[1] == 0:
                st.error(
                    "Tidak ada vocabulary yang terbentuk. "
                    "Periksa data latih atau parameter min_df.")
                st.stop()

            # ==========================================
            # SIMPAN SESSION
            # ==========================================

            st.session_state["tfidf_data"] = {
                "vectorizer": vectorizer,
                "X_train": X_train,
                "X_test": X_test,

                "X_train_text": X_train_text.reset_index(drop=True),
                "X_test_text": X_test_text.reset_index(drop=True),

                "vocabulary": vocabulary,
                "feature_names": feature_names,
                "y_train": y_train.reset_index(drop=True),
                "y_test": y_test.reset_index(drop=True)}
            st.session_state["tfidf_split_signature"] = split_signature

            # ==========================================
            # HAPUS HASIL TAHAP BERIKUTNYA
            # ==========================================

            for key in [
                "trained_models",
                "prediction_result",
                "prediction_summary_tabel",
                "evaluation_result",
                "classification_report",
                "confusion_matrix",
                "ranking_result",
                "evaluasi_selesai"]:
                st.session_state.pop(key, None)

            status.success("✅ TF-IDF berhasil dilakukan.")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat proses TF-IDF: {e}")
            st.stop()

    # ==================================================
    # AMBIL HASIL TF-IDF
    # ==================================================

    tfidf = st.session_state["tfidf_data"]

    vectorizer = tfidf["vectorizer"]
    X_train = tfidf["X_train"]
    X_test = tfidf["X_test"]
    vocabulary = tfidf["vocabulary"]
    feature_names = tfidf["feature_names"]

    y_train = tfidf["y_train"].reset_index(drop=True)
    y_test = tfidf["y_test"].reset_index(drop=True)


    # ==================================================
    # DATA PENDUKUNG
    # ==================================================

    ringkasan = buat_ringkasan(X_train, X_test, feature_names)

    # ==================================================
    # TABS
    # ==================================================

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Dataset",
        "Proses TF-IDF",
        "Vocabulary",
        "Hasil TF-IDF",
        "Visualisasi TF-IDF",
        "Dataset Siap Klasifikasi"])

    # ==================================================
    # TAB 1
    # ==================================================

    with tab1:
        st.subheader("Dataset untuk TF-IDF")
        st.markdown("""
        Data latih dan data uji berasal dari proses **Split Data**.
        Data latih digunakan untuk membentuk vocabulary dan menghitung
        bobot TF-IDF, sedangkan data uji hanya ditransformasikan
        menggunakan vocabulary yang telah dibentuk dari data latih.
        """)
        st.markdown("---")

        col1, col2, col3 = st.columns(3)
        col1.metric("Data Latih", X_train.shape[0])
        col2.metric("Data Uji", X_test.shape[0])
        col3.metric("Jumlah Fitur", X_train.shape[1])
        st.markdown("---")

        st.info("""
        **Data leakage tidak terjadi** karena:

        - Data latih menggunakan `fit_transform()`
        - Data uji hanya menggunakan `transform()`
        - Vocabulary dibentuk hanya dari data latih""")
        st.markdown("---")

        st.write("### Preview Data Latih")
        train_preview = pd.DataFrame({"review_stemming": X_train_text, "Sentiment": y_train})
        tampilkan_tabel(train_preview,height=400, key="tfidf_dataset_train")
        st.markdown("---")

        st.write("### Preview Data Uji")
        test_preview = pd.DataFrame({"review_stemming": X_test_text, "Sentiment": y_test})
        tampilkan_tabel(test_preview,height=400, key="tfidf_dataset_test")

    # ==================================================
    # TAB 2
    # ==================================================

    with tab2:
        st.subheader("Proses Pembobotan TF-IDF")
        st.write("""
        TF-IDF digunakan untuk mengubah data teks menjadi
        representasi numerik berdasarkan tingkat kepentingan
        setiap kata pada dokumen.
        """)
        st.markdown("---")

        st.write("### Parameter TF-IDF")
        st.markdown("""
        <style>
        div[data-testid="stCode"] {
            border: 2px solid #5B4641 !important;
            border-radius: 12px !important;
            overflow: hidden !important;
            background-color: #FFFFFF !important;
        }

        div[data-testid="stCode"] pre {
            background-color: #FFFFFF !important;
            color: #000000 !important;
        }

        div[data-testid="stCode"] code {
            color: #000000 !important;
        }
        </style>
        """, unsafe_allow_html=True)
        st.code("""
        vectorizer = TfidfVectorizer(
            encoding="utf-8",
            decode_error="replace",
            min_df=2
            )

        X_train = vectorizer.fit_transform(X_train_text)
        X_test = vectorizer.transform(X_test_text)

        feature_names = vectorizer.get_feature_names_out()
        """, language="python")
        st.markdown("---")

        st.write("### Distribusi Data")
        col1, col2 = st.columns(2)
        with col1:
            train_distribution = (y_train.value_counts().rename_axis("Sentiment").reset_index(name="Jumlah"))
            tampilkan_tabel(train_distribution, height=129, key="tfidf_distribusi_train", compact=True)
        with col2:
            test_distribution = (y_test.value_counts().rename_axis("Sentiment").reset_index(name="Jumlah"))
            tampilkan_tabel(test_distribution, height=129, key="tfidf_distribusi_test", compact=True)
        st.markdown("---")

        st.write("### Tahapan Pembobotan TF-IDF")
        st.markdown("""
        1. Vocabulary dibentuk dari **data latih**.
        2. Term Frequency (TF) dihitung pada data latih.
        3. Inverse Document Frequency (IDF) dihitung berdasarkan data latih.
        4. Nilai TF dan IDF dikombinasikan menjadi bobot TF-IDF.
        5. Data uji ditransformasikan menggunakan vocabulary dan IDF
           yang telah diperoleh dari data latih.""")
        st.markdown("---")

        st.markdown("### Perhitungan TF-IDF")

        st.markdown("### 1. Term Frequency (TF)")
        st.latex(r'''TF(t,d)=f_{t,d}''')
        st.markdown("""
        **Keterangan:**

        - **TF(t,d)** : frekuensi kemunculan term *t* pada dokumen *d*.
        - **fₜ,₍d₎** : jumlah kemunculan term *t* pada dokumen *d*.""")
        st.info("""
        Term Frequency menunjukkan seberapa sering sebuah kata
        muncul di dalam suatu dokumen.""")
        st.markdown("---")

        st.markdown("### 2. Inverse Document Frequency (IDF)")
        st.latex(r'''IDF(t)=\log\left(\frac{N}{df(t)}\right)''')
        st.markdown("""
        **Keterangan:**

        - **N** : jumlah dokumen.
        - **df(t)** : jumlah dokumen yang mengandung term *t*.""")
        st.info("""
        Pada implementasi `TfidfVectorizer` scikit-learn, perhitungan
        IDF menggunakan formulasi smoothing secara default.""")
        st.markdown("---")

        st.markdown("### 3. Bobot TF-IDF")
        st.latex(r'''TF\!-\!IDF(t,d)=TF(t,d)\times IDF(t)''')
        st.info("""
        Bobot TF-IDF yang diperoleh kemudian digunakan sebagai
        fitur numerik untuk algoritma klasifikasi.""")
        st.markdown("---")

        col1, col2 = st.columns(2)
        col1.metric("Jumlah Vocabulary", len(feature_names))
        col2.metric("Jumlah Fitur", X_train.shape[1])
        st.success("""
        Tidak terjadi data leakage karena proses `fit()` hanya
        dilakukan pada data latih.""")

    # ==================================================
    # TAB 3
    # ==================================================

    with tab3:
        st.subheader("Vocabulary TF-IDF")
        st.markdown("""
        Vocabulary merupakan kumpulan term yang diperoleh dari
        data latih dan digunakan sebagai dasar pembentukan fitur TF-IDF.""")
        st.markdown("---")

        col1, col2 = st.columns(2)
        col1.metric("Jumlah Vocabulary", len(feature_names))
        col2.metric("Jumlah Fitur", X_train.shape[1])

        vocab_df = pd.DataFrame({
            "No": range(1, len(feature_names) + 1), "Vocabulary": feature_names})
        tampilkan_tabel(vocab_df, height=500, key="tfidf_vocabulary", compact=True)
        st.markdown("---")

        csv_vocab = vocab_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 Download Vocabulary", data=csv_vocab,
            file_name="vocabulary_tfidf.csv",mime="text/csv", use_container_width=True)


    # ==================================================
    # TAB 4
    # ==================================================

    with tab4:
        st.subheader("Hasil Pembobotan TF-IDF")
        st.markdown("""
        Hasil pembobotan TF-IDF ditampilkan dalam bentuk matriks.
        Setiap baris menunjukkan term, sedangkan setiap kolom
        menunjukkan dokumen. Nilai pada matriks merupakan bobot
        TF-IDF dari setiap term pada masing-masing dokumen.
        """)
        st.markdown("---")

        # ----------------------------------------------
        # DATA LATIH
        # ----------------------------------------------

        st.write("### Matriks TF-IDF Data Latih")

        train_tfidf = buat_preview_matrix_transpose(
            X_train,
            feature_names,
            jumlah_dokumen=10,
            jumlah_term=15
        )

        tampilkan_tabel(
            train_tfidf,
            height=450,
            key="tfidf_training_matrix",
            compact=True
        )

        csv_train = train_tfidf.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "📥 Download Matriks TF-IDF Data Latih",
            data=csv_train,
            file_name="tfidf_training_matrix.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        # ----------------------------------------------
        # DATA UJI
        # ----------------------------------------------

        st.write("### Matriks TF-IDF Data Uji")

        test_tfidf = buat_preview_matrix_transpose(
            X_test,
            feature_names,
            jumlah_dokumen=10,
            jumlah_term=15
        )

        tampilkan_tabel(
            test_tfidf,
            height=450,
            key="tfidf_testing_matrix",
            compact=True
        )

        csv_test = test_tfidf.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "📥 Download Matriks TF-IDF Data Uji",
            data=csv_test,
            file_name="tfidf_testing_matrix.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.info("""
        Tabel menampilkan maksimal 10 dokumen dan 15 term
        sebagai contoh hasil pembobotan TF-IDF. Term dipilih
        berdasarkan total bobot tertinggi pada dokumen yang
        ditampilkan. Seluruh matriks TF-IDF tetap tersimpan
        dalam bentuk Sparse Matrix (CSR).
        """)


    # ==================================================
    # TAB 5
    # ==================================================

    with tab5:
        st.subheader("Visualisasi TF-IDF")
        st.markdown("""
        Visualisasi menampilkan term dengan bobot TF-IDF rata-rata
        tertinggi pada data latih.""")
        st.markdown("---")

        # ----------------------------------------------
        # RATA-RATA BOBOT
        # ----------------------------------------------

        tfidf_mean, top20 = buat_top_tfidf(X_train, feature_names)
        st.write("### 20 Kata dengan Bobot TF-IDF Tertinggi")
        tampilkan_tabel(top20, height=500, key="tfidf_top20", compact=True)
        st.markdown("---")

        st.write("### Grafik Bobot TF-IDF")
        tampilkan_grafik_tfidf(top20, height=390, key="tfidf_chart")
        st.markdown("---")

        st.write("### Statistik TF-IDF")
        col1, col2, col3 = st.columns(3)
        col1.metric("Jumlah Vocabulary", len(feature_names))
        col2.metric("Nilai Maksimum", f"{tfidf_mean['Weight'].max():.4f}")
        col3.metric("Nilai Rata-rata", f"{tfidf_mean['Weight'].mean():.4f}")

    # ==================================================
    # TAB 6
    # ==================================================

    with tab6:
        st.subheader("Dataset Siap Klasifikasi")
        st.markdown("""
        Data telah berhasil diubah menjadi representasi numerik
        menggunakan TF-IDF dan siap digunakan pada tahap
        **Pelatihan Model**.""")
        st.markdown("---")

        col1, col2, col3 = st.columns(3)
        col1.metric("Data Latih", X_train.shape[0])
        col2.metric("Data Uji", X_test.shape[0])
        col3.metric("Jumlah Fitur", X_train.shape[1])
        st.markdown("---")

        st.write("### Ringkasan TF-IDF")
        tampilkan_tabel(ringkasan, height=261, key="tfidf_ringkasan", compact=True)
        st.markdown("---")

        st.write("""
        Dataset TF-IDF selanjutnya akan digunakan oleh:

        1. Naïve Bayes
        2. Support Vector Machine (SVM)
        3. K-Nearest Neighbor (KNN)
        4. Decision Tree""")
        st.success("✅ Dataset TF-IDF siap digunakan pada proses Pelatihan Model.")