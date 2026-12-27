import streamlit as st
import pandas as pd
import time
from components.aggrid import tampilkan_tabel
from components.distributions import tampilkan_distribusi_label
from st_aggrid import (
    AgGrid,
    GridOptionsBuilder,
    JsCode,
)

st.title("Labeling Sentimen")
st.caption("Memberikan label sentimen pada setiap ulasan sebagai kelas target yang digunakan dalam proses pelatihan model.")
st.divider()

st.write("""
### Labeling Sentimen
Tahap ini bertujuan memberikan label sentimen pada setiap ulasan menggunakan metode **Lexicon Based Sentiment Analysis** dengan kamus InSet (Indonesian Sentiment Lexicon).
Proses labeling dilakukan dengan cara:

- Menghitung jumlah kata positif yang terdapat pada ulasan.
- Menghitung jumlah kata negatif yang terdapat pada ulasan.
- Jika jumlah kata positif lebih banyak maka diberi label **Positive**.
- Jika jumlah kata negatif lebih banyak maka diberi label **Negative**.
- Jika jumlah keduanya sama maka diberi label **Neutral**.

Selanjutnya dilakukan **koreksi manual** terhadap beberapa data yang memiliki label kurang sesuai berdasarkan konteks kalimat, sehingga kualitas dataset menjadi lebih baik sebelum digunakan pada proses pelatihan model.
""")

# ======================================================
# Session State Labeling
# ======================================================

if "labeling_result" not in st.session_state:
    st.session_state["labeling_result"] = None

# ======================================================
# Cek preprocessing
# ======================================================

if ("preprocessing" not in st.session_state
    or not isinstance(st.session_state["preprocessing"], pd.DataFrame)):
    st.warning("Silakan lakukan Preprocessing terlebih dahulu.")
    st.stop()

# ======================================================
# Ambil dataset
# ======================================================

if isinstance(st.session_state.get("labeling_result"), pd.DataFrame):
    dl = st.session_state["labeling_result"].copy()
    labeling_selesai = True
    st.success("✅ Hasil Labeling ditemukan.")
else:
    dl = st.session_state["preprocessing"].copy()
    labeling_selesai = False
    st.success("✅ Dataset hasil Preprocessing berhasil ditemukan.")

# ============================================
# Preview Dataset
# ============================================

preview = dl.copy()

for col in ["Kata_Baku", "Kata_Tidak_Baku", "review_token"]:
    if col in preview.columns:preview[col] = preview[col].apply(lambda x: ", ".join(map(str, x))
            if isinstance(x, list)
            else x)

st.write("### Preview Hasil Preprocessing")
tampilkan_tabel(preview, height=420, key="prev_label")

# ======================================================
# Tombol
# ======================================================

jalankan = st.button("▶ Jalankan Labeling", use_container_width=True)
if jalankan:
    # reset hasil lama
    st.session_state["labeling_result"] = None
    st.session_state["labeling_before_drop"] = None
    labeling_selesai = True
    status = st.empty()
    status.info("Melakukan pelabelan sentimen...")
if labeling_selesai:
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Memilih Kolom",
        "Lexicon Labeling",
        "Koreksi Manual",
        "Hapus Netral",
        "Distribusi Label",
        "Hasil Akhir"])

    # ======================================================
    # TAB 1
    # ======================================================

    with tab1:
        st.subheader("Dataset yang Digunakan")
        st.markdown("""
        Mnggunakan kolom **review_stemming** sebagai data masukan
        untuk proses pelabelan sentimen. Kolom tersebut merupakan hasil akhir
        dari tahap preprocessing sehingga setiap ulasan telah berada dalam
        bentuk kata dasar dan siap dilakukan proses labeling.
        """)
        st.markdown("---")

        tampil = dl[["review_stemming"]].copy()
        col1, col2 = st.columns(2)
        col1.metric("Jumlah Data", len(tampil))
        col2.metric("Jumlah Kolom", len(tampil.columns))
        tampilkan_tabel(tampil, height=450, key="data_label")

    # ======================================================
    # TAB 2
    # ======================================================

    with tab2:
        st.subheader("Lexicon Based Labeling")
        st.markdown("""
        Label sentimen secara otomatis menggunakan metode
        **Lexicon Based Sentiment Analysis** dengan kamus **InSet (Indonesian
        Sentiment Lexicon)**. Penentuan label dilakukan berdasarkan jumlah kata
        positif dan kata negatif yang terdapat pada setiap ulasan.
        """)
        st.markdown("---")

        if "Sentiment_Lexicon" not in dl.columns:
            status.info("Membaca Kamus Lexicon...")

            positive_lexicon = set(
                pd.read_csv(
                    "InSet-master/positive.tsv",
                    sep="\t",
                    header=None
                )[0]
            )

            negative_lexicon = set(
                pd.read_csv(
                    "InSet-master/negative.tsv",
                    sep="\t",
                    header=None
                )[0]
            )

            status.info("Melakukan Labeling...")

            def determine_sentiment(text):
                positive = sum(
                    word in positive_lexicon
                    for word in str(text).split()
                )

                negative = sum(
                    word in negative_lexicon
                    for word in str(text).split()
                )

                if positive > negative:
                    return "Positive"
                elif negative > positive:
                    return "Negative"
                else:
                    return "Neutral"

            hasil = []
            total = len(dl)

            for i, text in enumerate(dl["review_stemming"]):
                hasil.append(determine_sentiment(text))

                if i % 20 == 0 or i == total - 1:
                    status.info(f"Memproses {i+1}/{total}")

            # Menyimpan hasil asli Lexicon
            dl["Sentiment_Lexicon"] = hasil

            status.success("✅ Lexicon Labeling selesai.")

        # Membuat kolom hasil koreksi manual
        # hanya jika belum tersedia
        if "Sentiment" not in dl.columns:
            dl["Sentiment"] = dl["Sentiment_Lexicon"].copy()

        tampilkan_tabel(
            dl[["review_stemming", "Sentiment_Lexicon"]],
            height=650,
            key="prev_lex_label"
        )

        # Download hasil Lexicon Labeling
        csv_lexicon = dl[
            ["review_stemming", "Sentiment_Lexicon"]
        ].to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download Hasil Lexicon Labeling",
            data=csv_lexicon,
            file_name="hasil_lexicon_labeling.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        csv = dl.to_csv(index=False).encode("utf-8-sig")

    # ======================================================
    # TAB 3
    # ======================================================

    with tab3:
        st.subheader("Koreksi Manual")
        st.markdown("""
        Memperbaiki hasil pelabelan otomatis yang masih
        kurang sesuai dengan konteks kalimat. Koreksi dilakukan secara manual
        pada beberapa ulasan sehingga label sentimen menjadi lebih akurat
        sebelum digunakan pada proses pelatihan model.
        """)
        st.markdown("---")
        negative_index = [
            13,41,44,161,344,367,402,414,452,527,920,1017,1117,1134,
            1175,1194,1281,1300,1303,1396,1419,1455,1461,1545,1547,1564,1587,1591,
            1576,1592,1629,1787,1853,1962,1999,2150,2242,2244,2264,
            2265,2275,2294,2321,2798,2925,2939,2943,2952,2954,2996,3017,
            3096,3129]

        if "Sentiment" in dl.columns:
            if ("labeling_before_drop" in st.session_state
                and isinstance(st.session_state["labeling_before_drop"], pd.DataFrame)):
                dl = st.session_state["labeling_before_drop"].copy()
            else:
                dl.loc[negative_index, "Sentiment"] = "Negative"
                st.session_state["labeling_before_drop"] = dl.copy()
            st.write(f"{len(negative_index)} data berhasil dikoreksi menjadi Negative.")
            
            tampilkan_tabel(
                dl.loc[
                    negative_index,
                    ["review_stemming", "Sentiment_Lexicon", "Sentiment"]
                ],
                height=450,
                key="prev_manual"
            )

        else:
            st.warning("Silakan lakukan Lexicon Labeling terlebih dahulu.")
        st.markdown("---")

    # ======================================================
    # TAB 4
    # ======================================================

    with tab4:
        st.subheader("Hapus Data Netral")

        st.markdown("""
        Menghapus seluruh data yang memiliki label **Neutral**.
        Proses penghapusan dilakukan agar dataset hanya terdiri dari kelas
        **Positive** dan **Negative**, sehingga sesuai untuk proses klasifikasi
        sentimen pada penelitian ini.
        """)
        st.markdown("---")

        # Gunakan hasil koreksi manual jika ada, jika tidak gunakan hasil labeling
        if ("labeling_before_drop" in st.session_state
            and isinstance(st.session_state["labeling_before_drop"], pd.DataFrame)):
            dl_before = st.session_state["labeling_before_drop"].copy()
        elif "Sentiment" in dl.columns:
            dl_before = dl.copy()
        else:
            st.warning("Silakan lakukan Lexicon Labeling terlebih dahulu.")
            st.stop()

        sebelum = len(dl_before)
        netral = (dl_before["Sentiment"] == "Neutral").sum()
        dl_final = dl_before[dl_before["Sentiment"] != "Neutral"].copy()
        sesudah = len(dl_final)

        col1, col2, col3 = st.columns(3)
        col1.metric("Data Netral", netral)
        col2.metric("Sebelum", sebelum)
        col3.metric("Sesudah", sesudah)
        tampilkan_tabel(dl_final[["review_stemming", "Sentiment"]],height=450, key="hapus_netral")

    # ======================================================
    # TAB 5
    # ======================================================

    with tab5:
        st.subheader("Distribusi Label")
        st.markdown("""
        Menampilkan jumlah data pada setiap kelas sentimen setelah
        proses pelabelan dan penghapusan data netral. Distribusi label digunakan
        untuk mengetahui komposisi dataset yang akan digunakan pada tahap
        berikutnya.
        """)
        st.markdown("---")

        if ("labeling_before_drop" in st.session_state
            and isinstance(st.session_state["labeling_before_drop"],pd.DataFrame)):
            dl_final = (st.session_state["labeling_before_drop"].dropna(subset=["Sentiment"]))
            jumlah = dl_final["Sentiment"].value_counts()

            col1, col2, col3 = st.columns(3)
            col1.metric("Positive", jumlah.get("Positive", 0))
            col2.metric("Negative", jumlah.get("Negative", 0))
            col3.metric("Netral", 0)

            # ============================================
            # Distribusi Label
            # ============================================

            tampilkan_distribusi_label(jumlah)
        else:
            st.warning("Silakan lakukan Koreksi Manual terlebih dahulu.")

    # ======================================================
    # Simpan Hasil
    # ======================================================

    if jalankan:
        dl_final = st.session_state["labeling_before_drop"].copy()

        # Menghapus data Neutral
        dl_final = dl_final[dl_final["Sentiment"] != "Neutral"].copy()
        st.session_state["labeling"] = dl_final.copy()
        st.session_state["labeling_result"] = dl_final.copy()
        status.success("✅ Labeling berhasil dilakukan.")

    # ======================================================
    # TAB 6
    # ======================================================

    with tab6:
        st.subheader("Hasil Akhir")
        st.markdown("""
        Dataset telah memiliki label **Positive** dan **Negative** sehingga 
        siap digunakan pada proses **Split Data** sebagai tahap selanjutnya 
        dalam analisis sentimen.
        """)
        st.markdown("---")
        
        dl_final = st.session_state["labeling_result"].copy()
        tampilkan_tabel(dl_final[["review_stemming", "Sentiment"]],height=500, key="prev_final_label")
        csv = dl_final.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 Download Hasil Labeling",data=csv, 
            file_name="labeling.csv", mime="text/csv", use_container_width=True)