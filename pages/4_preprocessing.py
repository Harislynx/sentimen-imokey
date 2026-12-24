import streamlit as st
import pandas as pd
import re
import time

from kamus.normalisasi import norm
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory, StopWordRemover, ArrayDictionary)

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from components.aggrid import tampilkan_tabel

st.title("⚙️ Preprocessing")
st.caption("Melakukan normalisasi teks, tokenisasi, stopword removal, dan stemming untuk menghasilkan data yang siap dianalisis.")
st.divider()

# ======================================================
# Pastikan Cleaning sudah dilakukan
# ======================================================

cleaning_data = st.session_state.get("cleaning")
if not isinstance(cleaning_data, pd.DataFrame):
    st.warning("Silakan lakukan Cleaning Data terlebih dahulu.")
    st.stop()

# ======================================================
# Ambil dataset
# ======================================================

if "cleaning" not in st.session_state or st.session_state["cleaning"] is None:
    st.warning("Silakan lakukan Cleaning Data terlebih dahulu.")
    st.stop()

if isinstance(st.session_state.get("preprocessing_result"), pd.DataFrame):
    dp = st.session_state["preprocessing_result"].copy()
    preprocessing_selesai = True
    st.success("✅ Hasil Preprocessing ditemukan.")
else:
    dp = st.session_state["cleaning"].copy()
    preprocessing_selesai = False
    st.success("✅ Dataset hasil Cleaning berhasil ditemukan.")

st.write("### Preview Hasil Cleaning")

# Tampilkan seluruh data saat pertama kali preprocessing
# Jika hasil preprocessing sudah tersedia, tampilkan 10 baris saja
if isinstance(st.session_state.get("preprocessing_result"), pd.DataFrame):
    tampilkan_tabel(dp.head(10), height=420)
else:
    tampilkan_tabel(dp, height=420)

# ======================================================
# Session State Preprocessing
# ======================================================

if "preprocessing_result" not in st.session_state:
    st.session_state["preprocessing_result"] = None

# ======================================================
# Tombol Proses
# ======================================================

jalankan = st.button("▶ Jalankan Preprocessing", use_container_width=True)
if jalankan:
    status_main = st.empty()
    status_main.info("Melakukan preprocessing data...")
    # reset hasil lama
    preprocessing_selesai = True

if preprocessing_selesai:
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📑 Memilih Kolom",
        "🔄 Normalisasi",
        "🚫 Stopword",
        "🪙 Tokenisasi",
        "🌱 Stemming",
        "✅ Hasil Akhir"])

    # ======================================================
    # TAB 1
    # ======================================================

    with tab1:
        st.subheader("📑 Memilih Kolom")
        st.markdown("""
        Tahap ini bertujuan memilih kolom **review_lower** sebagai data yang akan
        digunakan pada proses preprocessing. Kolom tersebut merupakan hasil dari
        proses Cleaning Data yang telah dibersihkan dari karakter yang tidak
        diperlukan serta diubah menjadi huruf kecil (*lowercase*). Selanjutnya,
        seluruh tahapan preprocessing seperti normalisasi, stopword removal,
        tokenisasi, dan stemming hanya dilakukan pada kolom **review_lower**.""")

        st.markdown("---")
        if len(dp.columns) > 2:
            tampil = dp[["review_lower"]]
        else:
            tampil = dp
        tampilkan_tabel(tampil, height=450)

    # ======================================================
    # TAB 2
    # ======================================================

    with tab2:
        st.subheader("🔄 Normalisasi")
        st.markdown("""
        Tahap normalisasi bertujuan mengubah kata-kata yang tidak baku menjadi
        kata baku agar penulisan menjadi lebih konsisten.""")
        st.markdown("---")

        # Loading
        for i in range(20):
            time.sleep(0.02)

        kamus_data = pd.read_excel("kamus/kamuskatabaku.xlsx")
        kamus_excel = dict(zip(kamus_data["tidak_baku"], kamus_data["kata_baku"]))
        kamus_semua = {**kamus_excel, **norm}

        def normalisasi(text):
            if not isinstance(text, str):
                return "", [], []

            words = text.split()
            hasil = []
            kata_baku = []
            kata_tidak_baku = []

            for word in words:
                if word in kamus_semua:
                    hasil.append(kamus_semua[word])
                    kata_baku.append(kamus_semua[word])
                    kata_tidak_baku.append(word)
                else:
                    hasil.append(word)
            return (" ".join(hasil), kata_baku, kata_tidak_baku)

        if "review_normtext" not in dp.columns:
            hasil = dp["review_lower"].apply(normalisasi)
            dp[["review_normtext", "Kata_Baku", "Kata_Tidak_Baku"]] = pd.DataFrame(
                hasil.tolist(), index=dp.index)

        jumlah_kata = dp["Kata_Tidak_Baku"].apply(len).sum()

        col1, col2 = st.columns(2)
        col1.metric("Jumlah Data", len(dp))
        col2.metric("Kata Dinormalisasi", jumlah_kata)

        st.info("Normalisasi dilakukan menggunakan gabungan **Kamus Kata Baku** dan **Dictionary Manual** sehingga kata-kata tidak baku dapat diubah menjadi bentuk baku sebelum proses analisis sentimen.")

        tampil = dp[["review_lower",
                     "review_normtext",
                     "Kata_Tidak_Baku",
                     "Kata_Baku"]].copy()

        tampil["Kata_Baku"] = tampil["Kata_Baku"].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
        tampil["Kata_Tidak_Baku"] = tampil["Kata_Tidak_Baku"].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
        tampilkan_tabel(tampil, height=450)

    # ======================================================
    # TAB 3
    # ======================================================

    with tab3:
        st.subheader("🚫 Stopword Removal")
        st.markdown("""
        Tahap Stopword Removal bertujuan menghapus kata-kata yang memiliki
        frekuensi kemunculan tinggi tetapi tidak memberikan informasi penting
        terhadap analisis sentimen.""")
        st.markdown("---")

        more_stop_words = ["lah", "yang", "loh", "dan", "barang", "produk", "pengiriman", 
                           "seller", "packing", "ukuran", "deskripsi", "foto", "admin", 
                           "cs", "bjir", "njir"]

        # Stopword bawaan Sastrawi
        stop_words = StopWordRemoverFactory().get_stop_words()

        # Pertahankan kata negasi
        kata_negasi = ["tidak"]

        for kata in kata_negasi:
            if kata in stop_words:
                stop_words.remove(kata)

        # Tambahkan stopword khusus penelitian
        stop_words.extend(more_stop_words)
        remover = StopWordRemover(ArrayDictionary(stop_words))

        if "review_stopword" not in dp.columns:
            dp["review_stopword"] = dp["review_normtext"].apply(remover.remove)

        st.metric("Jumlah Data", len(dp))
        st.info("""
        Stopword Removal dilakukan menggunakan **Sastrawi** dengan penambahan
        stopword khusus penelitian. Kata-kata negasi seperti **tidak, tak, bukan,
        belum, jangan, dan tanpa** dipertahankan karena berpengaruh terhadap
        penentuan polaritas sentimen.""")
        tampilkan_tabel(dp[["review_normtext", "review_stopword",]], height=450)

    # ======================================================
    # TAB 4
    # ======================================================

    with tab4:
        st.subheader("🪙 Tokenisasi")
        st.markdown("""
        Tahap tokenisasi bertujuan memecah setiap kalimat menjadi kumpulan kata
        (*token*). Hasil tokenisasi digunakan sebagai dasar pada proses stemming,
        sehingga setiap kata dapat diproses secara terpisah.""")
        st.markdown("---")

        if "review_token" not in dp.columns:
            dp["review_token"] = dp[
                "review_stopword"].fillna("").apply(lambda x: x.split())
        rata_token = round(dp["review_token"].apply(len).mean(),2)

        col1, col2 = st.columns(2)
        col1.metric("Jumlah Data",len(dp))
        col2.metric("Rata-rata Token",rata_token)

        tampil = dp[["review_stopword", "review_token"]].copy()
        tampil["review_token"] = tampil["review_token"].apply(
            lambda x: " | ".join(x) if isinstance(x, list) else str(x))
        tampilkan_tabel(tampil, height=450)

    # ======================================================
    # TAB 5
    # ======================================================

    with tab5:
        st.subheader("🌱 Stemming")
        st.markdown("""
        Tahap stemming bertujuan mengubah setiap kata menjadi bentuk dasarnya
        (*root word*) menggunakan algoritma **Sastrawi Stemmer**. Proses ini
        menghilangkan imbuhan sehingga kata-kata yang memiliki makna sama dapat
        direpresentasikan dalam bentuk yang seragam.""")
        st.markdown("---")

        if "review_stemming" not in dp.columns:
            stemmer = StemmerFactory().create_stemmer()
            hasil_stemming = []
            status_stemming = st.empty()
            timer = st.empty()

            # ============================================
            # Container hasil stemming dengan border
            # ============================================

            log_container = st.container()
            # Border coklat
            st.markdown("""
            <style>
            .stemming-log {
                border: 2Px solid #5B4641;
                border-radius: 12px;
                padding: 15px;
                background-color: #FFFFFF;
                height: 450px;
                overflow-y: auto;
                margin-top: 10px;
                margin-bottom: 10px;
            }
            .stemming-text {
                font-family: monospace;
                font-size: 14px;
                line-height: 1.8;
                color: #5B4641;
                white-space: pre-wrap;
            }
            </style>
            """, unsafe_allow_html=True)

            # Tempat output yang akan diperbarui
            log = st.empty()
            teks = ""
            total = len(dp)

            # ============================================
            # Mulai proses stemming
            # ============================================

            start = time.perf_counter()
            for i, tokens in enumerate(dp["review_token"]):
                hasil = " ".join(stemmer.stem(k)for k in tokens)
                hasil_stemming.append(hasil)
                # Tambahkan hasil ke log
                teks += hasil + "\n"
                # Waktu berjalan
                elapsed = time.perf_counter() - start
                status_stemming.info(f"Memproses data ke-{i+1} dari {total}")
                timer.metric("⏱ Waktu Berjalan", f"{elapsed:.2f} detik")

                # ========================================
                # Tampilkan log dengan border coklat
                # ========================================

                log.markdown(
                    f"""
                    <div class="stemming-log">
                        <div class="stemming-text">{teks}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # ============================================
            # Simpan hasil
            # ============================================

            dp["review_stemming"] = hasil_stemming
            total_time = time.perf_counter() - start
            status_stemming.success("✅ Proses stemming sudah selesai")
            timer.metric("⏱ Total Waktu",f"{total_time:.2f} detik")

        # ============================================
        # Tabel hasil akhir
        # ============================================

        tampil = dp[["review_token", "review_stemming"]].copy()
        tampil["review_token"] = tampil["review_token"].apply(
            lambda x: " | ".join(x) if isinstance(x, list) else str(x))
        tampilkan_tabel(tampil.head(10), height=450, key="stemming_result")

    # ======================================================
    # Simpan Hasil
    # ======================================================

    if jalankan:
        st.session_state["preprocessing"] = dp.copy()
        st.session_state["preprocessing_result"] = dp.copy()
        status_main.success("✅ Preprocessing berhasil dilakukan.")

    # ======================================================
    # TAB 6
    # ======================================================

    with tab6:
        st.subheader("✅ Hasil Preprocessing")
        st.markdown("""
        Seluruh ulasan telah melalui proses normalisasi, stopword removal,
        tokenisasi, dan stemming sehingga menghasilkan representasi teks
        yang lebih seragam. Dataset hasil preprocessing siap digunakan pada
        tahap **Labeling Sentimen**.""")
        st.markdown("---")

        preview = dp.copy()
        for col in ["Kata_Baku", "Kata_Tidak_Baku", "review_token"]:
            if col in preview.columns: preview[col] = preview[col].apply(
                    lambda x: ", ".join(map(str, x)) if isinstance(x, list) else x)

        tampilkan_tabel(preview, height=500)
        download_df = preview.copy()
        csv = download_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 Download Hasil Preprocessing", data=csv, 
            file_name="preprocessing.csv", mime="text/csv", use_container_width=True)