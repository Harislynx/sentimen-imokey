import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split

from components.aggrid import tampilkan_tabel
from components.distributions import tampilkan_distribusi_split


# =====================================================
# KONFIGURASI SPLIT
# =====================================================

TEST_SIZE = 0.20
TRAIN_SIZE = 1 - TEST_SIZE
RANDOM_STATE = 30
TEXT_COLUMN = "review_stemming"
LABEL_COLUMN = "Sentiment"

# =====================================================
# HEADER
# =====================================================

st.title("✂️ Split Data")
st.caption(
    "Membagi dataset menjadi data latih dan data uji "
    "berdasarkan rasio yang telah ditentukan sebelum "
    "proses pembentukan fitur TF-IDF.")
st.divider()

# =====================================================
# VALIDASI DATASET LABELING
# =====================================================

if ("labeling" not in st.session_state
    or not isinstance(
        st.session_state["labeling"],
        pd.DataFrame)):
    st.warning("Silakan lakukan Labeling terlebih dahulu.")
    st.stop()
dataset = st.session_state["labeling"].copy()

# =====================================================
# VALIDASI DATASET KOSONG
# =====================================================

if dataset.empty:
    st.error(
        "Dataset hasil labeling kosong. "
        "Silakan periksa kembali proses preprocessing "
        "dan labeling.")
    st.stop()

# =====================================================
# VALIDASI KOLOM
# =====================================================

required_columns = [TEXT_COLUMN, LABEL_COLUMN]
missing_columns = [
    column
    for column in required_columns
    if column not in dataset.columns]
if missing_columns:
    st.error("Kolom yang diperlukan tidak ditemukan.")

    st.write("Kolom yang hilang:")
    tampilkan_tabel(pd.DataFrame({"Kolom": missing_columns}),height=150, key="split_missing_columns")
    
    st.write("Kolom yang tersedia:")
    tampilkan_tabel(pd.DataFrame({"Kolom": dataset.columns.tolist()}), height=250, key="split_available_columns")
    st.stop()

# =====================================================
# VALIDASI NILAI KOSONG
# =====================================================

data_split = dataset[[TEXT_COLUMN, LABEL_COLUMN]].copy()
# Hapus baris kosong pada teks
data_split[TEXT_COLUMN] = (data_split[TEXT_COLUMN].fillna("").astype(str).str.strip())
# Hapus label kosong
data_split[LABEL_COLUMN] = (data_split[LABEL_COLUMN].fillna("").astype(str).str.strip())

empty_text_count = (data_split[TEXT_COLUMN] == "").sum()
empty_label_count = (data_split[LABEL_COLUMN] == "").sum()

if empty_text_count > 0:data_split = data_split[data_split[TEXT_COLUMN] != ""].copy()
if empty_label_count > 0:data_split = data_split[data_split[LABEL_COLUMN] != ""].copy()

# =====================================================
# VALIDASI SETELAH PEMBERSIHAN
# =====================================================

if data_split.empty:
    st.error(
        "Tidak terdapat data yang dapat digunakan "
        "untuk proses Split Data.")
    st.stop()

# =====================================================
# VALIDASI JUMLAH KELAS
# =====================================================

label_counts = (data_split[LABEL_COLUMN].value_counts().sort_index())

if len(label_counts) < 2:
    st.error(
        "Dataset harus memiliki minimal 2 kelas "
        "sentimen untuk melakukan klasifikasi.")
    st.stop()

# =====================================================
# VALIDASI STRATIFIED SPLIT
# =====================================================

minimum_class_count = label_counts.min()
if minimum_class_count < 2:
    st.error(
        "Stratified Split tidak dapat dilakukan karena "
        "terdapat kelas dengan jumlah data kurang dari 2.")
    st.write("Distribusi label:")
    tampilkan_tabel(label_counts.rename("Jumlah").reset_index(), height=200, key="split_invalid_distribution")
    st.stop()

# =====================================================
# DETEKSI DATASET BERUBAH
# =====================================================

labeling_signature = (len(data_split),
    tuple(data_split.columns),
    tuple(data_split[LABEL_COLUMN].value_counts().sort_index().items()))

previous_signature = st.session_state.get("split_dataset_signature")
if previous_signature != labeling_signature:
    for key in [
        "split_data",
        "split_dataset_signature"]:
        st.session_state.pop(key, None)
    st.session_state["split_dataset_signature"] = labeling_signature

# =====================================================
# STATUS SESSION
# =====================================================

if ("split_data" in st.session_state
    and isinstance(st.session_state["split_data"], dict)):
    split_selesai = True
    st.success("✅ Hasil Split Data ditemukan.")
else:
    split_selesai = False
    st.success("Dataset hasil labeling berhasil ditemukan.")

# =====================================================
# PREVIEW DATASET
# =====================================================

st.subheader("📑 Preview Dataset")
col1, col2, col3 = st.columns(3)
col1.metric("Jumlah Data", len(data_split))
col2.metric("Jumlah Kelas", data_split[LABEL_COLUMN].nunique())
col3.metric("Rasio Split", "80% : 20%")
st.markdown("---")
tampilkan_tabel(data_split, height=420, key="split_preview_dataset")

# =====================================================
# TOMBOL
# =====================================================

jalankan = st.button("▶ Jalankan Split Data", use_container_width=True)

# =====================================================
# PROSES SPLIT
# =====================================================

if jalankan:
    status = st.empty()
    status.info("Sedang melakukan Split Data...")
    X = data_split[TEXT_COLUMN]
    y = data_split[LABEL_COLUMN]

    # ---------------------------------------------
    # Train-Test Split
    # ---------------------------------------------

    try:
        X_train_text, X_test_text, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=RANDOM_STATE)
    except ValueError as error:
        status.empty()
        st.error("Split Data gagal dilakukan.")
        st.exception(error)

        st.info(
            "Periksa jumlah data pada setiap kelas "
            "sentimen. Stratified Split membutuhkan "
            "jumlah data yang cukup pada setiap kelas.")
        st.stop()

    # ---------------------------------------------
    # Reset Index
    # ---------------------------------------------

    X_train_text = (X_train_text.reset_index(drop=True))
    X_test_text = (X_test_text.reset_index(drop=True))
    y_train = (y_train.reset_index(drop=True))
    y_test = (y_test.reset_index(drop=True))

    # ---------------------------------------------
    # Simpan
    # ---------------------------------------------

    st.session_state["split_data"] = {
        "X_train_text": X_train_text,
        "X_test_text": X_test_text,

        "review_train": X_train_text,
        "review_test": X_test_text,

        "y_train": y_train,
        "y_test": y_test,

        "test_size": TEST_SIZE,
        "train_size": TRAIN_SIZE,
        "random_state": RANDOM_STATE,
        "stratify": True}

    st.session_state["split_dataset_signature"] = labeling_signature
    split_selesai = True
    status.success("✅ Split Data berhasil dilakukan.")

# =====================================================
# JIKA BELUM SPLIT
# =====================================================

if not split_selesai:
    st.info(
        "Klik **Jalankan Split Data** untuk "
        "membagi dataset menjadi data latih dan data uji.")
    st.stop()

# =====================================================
# AMBIL HASIL SPLIT
# =====================================================

split = st.session_state["split_data"]

X_train_text = split["X_train_text"]
X_test_text = split["X_test_text"]

y_train = split["y_train"]
y_test = split["y_test"]

# =====================================================
# DATAFRAME TRAINING DAN TESTING
# =====================================================

train_df = pd.DataFrame({TEXT_COLUMN: X_train_text, LABEL_COLUMN: y_train})
test_df = pd.DataFrame({TEXT_COLUMN: X_test_text, LABEL_COLUMN: y_test})

# =====================================================
# DISTRIBUSI LABEL
# =====================================================

distribusi = pd.DataFrame({
    "Training": y_train.value_counts(),
    "Testing": y_test.value_counts()}).fillna(0).astype(int)
distribusi["Total"] = (distribusi["Training"] + distribusi["Testing"])
distribusi.index.name = "Sentiment"
distribusi = (distribusi.reset_index())

# =====================================================
# RINGKASAN
# =====================================================

ringkasan = pd.DataFrame({
    "Keterangan": [
        "Jumlah Data",
        "Data Latih",
        "Data Uji",
        "Training Size",
        "Testing Size",
        "Random State",
        "Stratify",
        "Kolom Teks",
        "Kolom Label"],
    "Nilai": [
        len(data_split),
        len(y_train),
        len(y_test),
        f"{TRAIN_SIZE:.0%}",
        f"{TEST_SIZE:.0%}",
        RANDOM_STATE,
        "Sentiment",
        TEXT_COLUMN,
        LABEL_COLUMN]})

# =====================================================
# DOWNLOAD
# =====================================================

csv_train = (train_df.to_csv(index=False).encode("utf-8-sig"))
csv_test = (test_df.to_csv(index=False).encode("utf-8-sig"))
split_download = pd.concat(
    [train_df.assign(Subset="Training"),
     test_df.assign(Subset="Testing")],ignore_index=True)
csv_split = (split_download.to_csv(index=False).encode("utf-8-sig"))

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📑 Dataset",
    "⚙️ Proses Split",
    "📊 Distribusi Data",
    "📈 Data Latih & Data Uji",
    "✅ Dataset Siap TF-IDF"
])

# =====================================================
# TAB 1
# =====================================================

with tab1:
    st.subheader("📑 Dataset Hasil Labeling")
    st.markdown("""
    Dataset hasil labeling digunakan sebagai input
    untuk proses pembagian data menjadi **data latih**
    dan **data uji**.
    """)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Data", len(data_split))
    col2.metric("Data Latih", len(y_train))
    col3.metric("Data Uji", len(y_test))
    st.markdown("---")

    tampilkan_tabel(data_split, height=450, key="split_dataset_labeling")
    st.info(
        "Dataset hasil Labeling digunakan sebagai "
        "input proses Split Data.")

# =====================================================
# TAB 2
# =====================================================

with tab2:
    st.subheader("⚙️ Proses Split Data")
    st.markdown("""
    Dataset dibagi menggunakan metode **Train-Test Split**
    dengan rasio **80% data latih dan 20% data uji**.

    Proses menggunakan **stratify** berdasarkan label
    sentimen agar proporsi setiap kelas tetap relatif
    terjaga pada data latih dan data uji.
    """)
    st.markdown("---")
    st.code("""
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=30)""", language="python")
    st.markdown("---")

    col1, col2 = st.columns(2)
    col1.metric("Data Latih", len(y_train))
    col2.metric("Data Uji", len(y_test))
    st.markdown("---")

    st.write("### Konfigurasi")
    tampilkan_tabel(ringkasan, height=361, key="split_configuration", compact=True)
    st.info(
        "Split dilakukan sebelum TF-IDF untuk menjaga "
        "agar proses pembentukan fitur tidak mengalami "
        "data leakage.")

# =====================================================
# TAB 3
# =====================================================

with tab3:
    st.subheader("📊 Distribusi Data")
    st.markdown("""
    Distribusi menunjukkan jumlah data setiap kelas
    sentimen pada data latih dan data uji.
    """)
    st.markdown("---")

    tampilkan_tabel(distribusi, height=129, key="split_distribution_table", compact=True)
    st.markdown("---")

    tampilkan_distribusi_split(distribusi.set_index("Sentiment"), key="split_distribution_chart")

# =====================================================
# TAB 4
# =====================================================

with tab4:
    st.subheader("📈 Hasil Split Data")
    st.markdown("""
    Berikut merupakan hasil pembagian dataset menjadi
    data latih dan data uji.
    """)
    st.markdown("---")

    st.write("### Data Latih")
    tampilkan_tabel(train_df, height=450, key="split_training_data")
    st.download_button("📥 Download Data Latih", data=csv_train,
        file_name="training_data.csv", mime="text/csv", use_container_width=True)
    st.markdown("---")

    st.write("### Data Uji")
    tampilkan_tabel(test_df, height=450, key="split_testing_data")
    st.download_button("📥 Download Data Uji", data=csv_test,
        file_name="testing_data.csv", mime="text/csv", use_container_width=True)

# =====================================================
# TAB 5
# =====================================================

with tab5:
    st.subheader("✅ Dataset Siap TF-IDF")
    st.markdown("""
    Data latih dan data uji telah terbentuk dan siap
    digunakan pada tahap **TF-IDF**.

    Pada tahap TF-IDF, vectorizer harus:

    1. Menggunakan `fit_transform()` hanya pada data latih.
    2. Menggunakan `transform()` pada data uji.
    3. Tidak melakukan `fit()` ulang pada data uji.

    Dengan demikian, informasi dari data uji tidak digunakan
    untuk membentuk vocabulary maupun bobot TF-IDF pada data latih.
    """)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("Training", len(y_train))
    col2.metric("Testing", len(y_test))
    col3.metric("Split", "80% : 20%")
    st.markdown("---")

    tampilkan_tabel(ringkasan, height=294, key="split_final_summary", compact=True)
    st.markdown("---")

    st.download_button("📥 Download Hasil Split Data", data=csv_split,
        file_name="split_data.csv", mime="text/csv", use_container_width=True)
    st.markdown("---")

    st.success("✅ Dataset siap digunakan pada proses TF-IDF.")
    st.info("""
    **Urutan proses berikutnya:**

    Split Data
    ↓
    TF-IDF pada Data Latih → `fit_transform()`
    ↓
    TF-IDF pada Data Uji → `transform()`
    ↓
    Training Model
    ↓
    Prediksi
    ↓
    Evaluasi""")