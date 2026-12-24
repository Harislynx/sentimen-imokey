import re
import pandas as pd
import streamlit as st
from components.aggrid import tampilkan_tabel


# =====================================================
# KONFIGURASI
# =====================================================

REQUIRED_COLUMN = "review"

# =====================================================
# HEADER
# =====================================================

st.title("🧹 Cleaning Data")
st.caption(
    "Membersihkan data ulasan dari karakter dan informasi "
    "yang tidak diperlukan sebelum proses preprocessing.")
st.divider()

# =====================================================
# VALIDASI DATASET
# =====================================================

if ("dataset" not in st.session_state
     or not isinstance(st.session_state["dataset"], pd.DataFrame)
     or st.session_state["dataset"].empty):
    st.warning("Silakan upload dataset terlebih dahulu.")
    st.stop()

dc = st.session_state["dataset"].copy()
filename = st.session_state.get("filename", "Dataset")

# =====================================================
# VALIDASI KOLOM
# =====================================================

if REQUIRED_COLUMN not in dc.columns:
    st.error(f"Kolom **`{REQUIRED_COLUMN}`** tidak ditemukan pada dataset.")
    st.write("Kolom yang tersedia:")

    kolom_df = pd.DataFrame({"Kolom": dc.columns.tolist()})
    tampilkan_tabel(kolom_df, height=250, key="cleaning_available_columns")

    st.info("Pastikan dataset memiliki kolom `review` "
            "yang berisi teks ulasan.")
    st.stop()

# =====================================================
# DETEKSI DATASET BERUBAH
# =====================================================

dataset_signature = (filename, len(dc), tuple(dc.columns))
previous_signature = st.session_state.get("cleaning_dataset_signature")

if previous_signature != dataset_signature:
    for key in [
        "cleaning",
        "cleaning_result",
        "cleaning_info",
        "cleaning_dataset_signature"]:
        st.session_state.pop(key, None)
    st.session_state["cleaning_dataset_signature"] = (dataset_signature)

# =====================================================
# INFORMASI DATASET
# =====================================================


# =====================================================
# PREVIEW DATASET
# =====================================================

st.subheader("📑 Preview Dataset")
tampilkan_tabel(dc, height=420, key="cleaning_dataset_raw")
st.divider()

# =====================================================
# FUNGSI CLEANING
# =====================================================

def clean_review(text):
    """
    Membersihkan teks ulasan.

    Proses:
    1. Menangani nilai kosong.
    2. Menghapus URL.
    3. Mengubah newline menjadi spasi.
    4. Menghapus pola atribut seperti:
       Tampilan:, Warna:, Ukuran:, dll.
    5. Menghapus karakter selain huruf, angka, dan spasi.
    6. Menghapus spasi berlebih.
    """

    if pd.isna(text):
        return ""
    text = str(text)


    # Hapus URL
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)
    # Hapus pola atribut:
    text = re.sub(r"\b[A-Za-zÀ-ÿ0-9]+\s*:\s*", " ", text)
    # Newline menjadi spasi
    text = re.sub(r"[\r\n\t]+", " ", text)
    # Hanya huruf, angka, dan spasi
    text = re.sub(r"[^A-Za-zÀ-ÿ0-9\s]", " ", text)
    # Hapus spasi berlebih
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# =====================================================
# TOMBOL CLEANING
# =====================================================

jalankan = st.button("▶ Jalankan Cleaning Data", use_container_width=True)

# =====================================================
# PROSES CLEANING
# =====================================================

if jalankan:
    status = st.empty()
    status.info("Sedang melakukan proses cleaning data...")

    # =================================================
    # 1. MEMILIH KOLOM
    # =================================================

    data1 = dc[[REQUIRED_COLUMN]].copy()

    # =================================================
    # 2. MENGHAPUS NILAI KOSONG
    # =================================================

    before_nan = len(data1)
    missing_value = data1[REQUIRED_COLUMN].isna().sum()
    data2 = data1.dropna(subset=[REQUIRED_COLUMN]).copy()
    after_nan = len(data2)

    # =================================================
    # 3. CLEANING TEKS
    # =================================================

    data3 = data2.copy()
    data3["review_clean"] = (data3[REQUIRED_COLUMN].apply(clean_review))

    # =================================================
    # 4. CASE FOLDING
    # =================================================

    data4 = data3.copy()
    data4["review_lower"] = (data4["review_clean"].str.lower())

    # =================================================
    # 5. HAPUS TEKS KOSONG SETELAH CLEANING
    # =================================================

    before_empty = len(data4)
    data4 = data4[data4["review_lower"].str.strip() != ""].copy()
    empty_after_cleaning = (before_empty - len(data4))

    # =================================================
    # 6. HAPUS DUPLIKAT
    # =================================================

    before_duplicate = len(data4)
    duplicate_count = data4.duplicated(subset=["review_lower"]).sum()

    data5 = (data4.drop_duplicates(
             subset=["review_lower"],
             keep="first").reset_index(drop=True))
    after_duplicate = len(data5)

    # =================================================
    # HASIL TAHAPAN
    # =================================================

    hasil = {
        "kolom": data1.copy(),
        "nan": data2.copy(),
        "clean": data3.copy(),
        "lower": data4.copy(),
        "final": data5.copy()}

    # =================================================
    # INFORMASI
    # =================================================

    info = {
        "before_nan": before_nan,
        "missing_value": missing_value,
        "after_nan": after_nan,

        "before_empty": before_empty,
        "empty_after_cleaning": empty_after_cleaning,

        "before_duplicate": before_duplicate,
        "duplicate": duplicate_count,
        "after_duplicate": after_duplicate,

        "final_data": len(data5)
    }

    # =================================================
    # SIMPAN SESSION STATE
    # =================================================

    st.session_state["cleaning"] = data5.copy()
    st.session_state["cleaning_result"] = hasil
    st.session_state["cleaning_info"] = info
    st.session_state["cleaning_dataset_signature"] = (dataset_signature)
    status.success("✅ Cleaning data berhasil dilakukan.")

# =====================================================
# TAMPILKAN HASIL
# =====================================================

if ("cleaning_result" not in st.session_state
    or "cleaning_info" not in st.session_state):
    st.info("Klik **Jalankan Cleaning Data** untuk memulai proses.")
    st.stop()

hasil = st.session_state["cleaning_result"]
info = st.session_state["cleaning_info"]

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📑 Memilih Kolom",
    "❌ Hapus NaN",
    "🧹 Cleaning Teks",
    "🔤 Case Folding",
    "🗑️ Hapus Duplikat",
    "✅ Hasil Akhir"])


# =====================================================
# TAB 1
# =====================================================

with tab1:
    st.subheader("📑 Memilih Kolom")
    st.markdown("""
    Tahap ini memilih kolom **review** dari dataset.
    Kolom tersebut berisi ulasan pengguna yang akan
    digunakan sebagai data utama dalam analisis sentimen.""")
    st.markdown("---")

    st.metric("Jumlah Data", len(hasil["kolom"]))
    tampilkan_tabel(hasil["kolom"], height=450, key="cleaning_select_column")

# =====================================================
# TAB 2
# =====================================================

with tab2:
    st.subheader("❌ Menghapus Nilai Kosong")
    st.markdown("""
    Data yang memiliki nilai kosong pada kolom ulasan
    dihapus agar seluruh data yang digunakan pada tahap
    berikutnya memiliki teks ulasan.""")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    c1.metric("Missing Value", info["missing_value"])
    c2.metric("Sebelum", info["before_nan"])
    c3.metric("Sesudah", info["after_nan"])
    st.markdown("---")

    tampilkan_tabel(hasil["nan"], height=450, key="cleaning_remove_nan")

# =====================================================
# TAB 3
# =====================================================

with tab3:
    st.subheader("🧹 Membersihkan Karakter dan Format Teks")
    st.markdown("""
    Proses cleaning dilakukan untuk menghilangkan
    karakter atau informasi yang tidak diperlukan.

    Proses meliputi:

    1. Menghapus URL.
    2. Menghapus pola atribut seperti **Tampilan:**,
       **Warna:**, dan **Ukuran:**.
    3. Mengubah newline menjadi spasi.
    4. Menghapus karakter khusus.
    5. Menghapus spasi berlebih.""")
    st.markdown("---")

    tampilkan_tabel(hasil["clean"][["review", "review_clean"]], 
        height=450, key="cleaning_text_result")

# =====================================================
# TAB 4
# =====================================================

with tab4:
    st.subheader("🔤 Case Folding")
    st.markdown("""
    Case Folding mengubah seluruh huruf menjadi
    **lowercase** agar penulisan kata menjadi konsisten.""")
    st.markdown("---")

    tampilkan_tabel(hasil["lower"][["review_clean", "review_lower"]],
        height=450,key="cleaning_case_folding")


# =====================================================
# TAB 5
# =====================================================

with tab5:
    st.subheader("🗑️ Menghapus Data Duplikat")
    st.markdown("""
    Data dengan isi ulasan yang sama dihapus agar
    satu ulasan tidak muncul lebih dari satu kali
    dalam dataset.""")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    c1.metric("Duplikat", info["duplicate"])
    c2.metric("Sebelum", info["before_duplicate"])
    c3.metric("Sesudah", info["after_duplicate"])
    st.markdown("---")

    tampilkan_tabel(hasil["final"], height=450, key="cleaning_duplicate")

# =====================================================
# TAB 6
# =====================================================

with tab6:
    st.subheader("✅ Hasil Cleaning")
    st.markdown("""
    Seluruh ulasan telah melalui proses cleaning
    dan siap digunakan pada tahap **Preprocessing**.""")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("Data Awal", info["before_nan"])
    col2.metric("Data Akhir", info["final_data"])
    col3.metric("Data Dihapus", info["before_nan"] - info["final_data"])
    st.markdown("---")

    tampilkan_tabel(hasil["final"], height=500, key="cleaning_final")
    st.markdown("---")

    csv = hasil["final"].to_csv(index=False).encode("utf-8-sig")
    st.download_button(label="📥 Download Hasil Cleaning", data=csv,
        file_name="cleaning_data.csv", mime="text/csv", use_container_width=True)
    st.success(
        "✅ Dataset hasil cleaning siap digunakan "
        "pada tahap Preprocessing.")