import streamlit as st
import pandas as pd
import re

from components.aggrid import tampilkan_tabel

from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory,
    StopWordRemover,
    ArrayDictionary
)

from Sastrawi.Stemmer.StemmerFactory import (
    StemmerFactory
)

from kamus.normalisasi import norm


# =====================================================
# HEADER
# =====================================================

st.title("🧪 Testing Model")
st.caption(
    "Menguji model menggunakan ulasan baru untuk mengetahui "
    "hasil klasifikasi sentimen secara langsung."
)
st.divider()

st.markdown("""
Halaman **Testing Model** digunakan untuk menguji model yang telah
berhasil dilatih menggunakan kalimat ulasan baru.

Kalimat yang dimasukkan pengguna akan melalui tahapan:

1. Cleaning
2. Case Folding
3. Normalisasi
4. Stopword Removal
5. Tokenisasi
6. Stemming
7. Pembobotan TF-IDF

Kemudian hasil pembobotan TF-IDF digunakan sebagai masukan
ke model klasifikasi yang dipilih untuk menentukan
label sentimen.
""")


# =====================================================
# VALIDASI MODEL
# =====================================================

trained_models = st.session_state.get("trained_models")
tfidf_data = st.session_state.get("tfidf_data")

if (
    not isinstance(trained_models, dict)
    or len(trained_models) == 0
):
    st.warning(
        "Silakan lakukan proses Pelatihan Model terlebih dahulu."
    )
    st.stop()

if (
    not isinstance(tfidf_data, dict)
):
    st.warning(
        "Silakan lakukan proses TF-IDF terlebih dahulu."
    )
    st.stop()


# =====================================================
# AMBIL DATA TF-IDF
# =====================================================

vectorizer = tfidf_data.get("vectorizer")
feature_names = tfidf_data.get("feature_names")

if vectorizer is None or feature_names is None:
    st.warning(
        "Data TF-IDF belum lengkap."
    )
    st.stop()


# =====================================================
# SESSION STATE
# =====================================================

if "testing_kalimat" not in st.session_state:
    st.session_state.testing_kalimat = ""

if "testing_hasil" not in st.session_state:
    st.session_state.testing_hasil = None

if "hasil_testing_prediksi" not in st.session_state:
    st.session_state.hasil_testing_prediksi = None


# =====================================================
# KAMUS NORMALISASI
# =====================================================

kamus_excel = pd.read_excel(
    "kamus/kamuskatabaku.xlsx"
)

kamus_excel = dict(
    zip(
        kamus_excel["tidak_baku"],
        kamus_excel["kata_baku"]
    )
)

kamus = {
    **kamus_excel,
    **norm
}


# =====================================================
# STOPWORD
# =====================================================

more_stop_words = [
    "lah",
    "yang",
    "loh",
    "dan",
    "barang",
    "produk",
    "pengiriman",
    "seller",
    "packing",
    "warna",
    "ukuran",
    "deskripsi",
    "foto",
    "admin",
    "cs",
    "bjir",
    "njir"
]

stop_words = (
    StopWordRemoverFactory()
    .get_stop_words()
)

kata_negasi = [
    "tidak",
    "tak",
    "bukan",
    "belum",
    "jangan",
    "tanpa"
]

for kata in kata_negasi:
    if kata in stop_words:
        stop_words.remove(kata)

stop_words.extend(more_stop_words)
stop_words = list(set(stop_words))

remover = StopWordRemover(
    ArrayDictionary(stop_words)
)

stemmer = (
    StemmerFactory()
    .create_stemmer()
)


# =====================================================
# PREPROCESSING
# =====================================================

def preprocessing(text):

    cleaning = re.sub(
        r"http\S+",
        " ",
        text
    )

    cleaning = re.sub(
        r"@\w+",
        " ",
        cleaning
    )

    cleaning = re.sub(
        r"\b[a-zA-Z]+\s*:\s*",
        " ",
        cleaning
    )

    cleaning = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        cleaning
    )

    cleaning = re.sub(
        r"\s+",
        " ",
        cleaning
    ).strip()

    lower = cleaning.lower()

    words = []

    for word in lower.split():
        words.append(
            kamus.get(word, word)
        )

    normalisasi = " ".join(words)

    stopword = remover.remove(
        normalisasi
    )

    token = stopword.split()

    stemming = " ".join(
        stemmer.stem(kata)
        for kata in token
    )

    return {
        "cleaning": cleaning,
        "lower": lower,
        "normalisasi": normalisasi,
        "stopword": stopword,
        "token": token,
        "stemming": stemming
    }


# =====================================================
# RINGKASAN MODEL
# =====================================================

st.subheader("Ringkasan Model")

ringkasan_model = pd.DataFrame({

    "Keterangan": [
        "Jumlah Model",
        "Jumlah Fitur TF-IDF",
        "Status Model"
    ],

    "Nilai": [
        len(trained_models),
        len(feature_names),
        "Siap Digunakan"
    ]
})

tampilkan_tabel(
    ringkasan_model,
    height=160,
    key="ringkasan_testing_model",
    compact=True
)

st.markdown("---")


# ======================================================
# RAW DATA ULASAN SEBELUM CLEANING
# ======================================================

st.subheader("📋 Raw Data Ulasan")

dataset_raw = st.session_state.get("dataset")

if (
    isinstance(dataset_raw, pd.DataFrame)
    and "review" in dataset_raw.columns
):

    raw_reviews = (
        dataset_raw["review"]
        .dropna()
        .astype(str)
        .reset_index(drop=True)
    )

    raw_df = pd.DataFrame({
        "No": range(1, len(raw_reviews) + 1),
        "Raw Review": raw_reviews
    })

    # Pilih ulasan dari dataset
    nomor_ulasan = st.selectbox(
        "Pilih Ulasan",
        options=range(len(raw_reviews)),
        format_func=lambda i: (
            f"Data {i + 1}: {raw_reviews.iloc[i][:100]}"
        ),
        key="pilih_raw_review"
    )

    if st.button(
        "📋 Gunakan Ulasan Terpilih",
        use_container_width=True,
        key="gunakan_raw_review"
    ):
        st.session_state["testing_kalimat"] = (
            raw_reviews.iloc[nomor_ulasan]
        )

        st.success(
            f"Ulasan data ke-{nomor_ulasan + 1} berhasil dimasukkan."
        )

else:
    st.warning(
        "Dataset mentah tidak ditemukan. "
        "Silakan upload dataset terlebih dahulu."
    )

st.markdown("---")


# =====================================================
# INPUT ULASAN
# =====================================================

st.subheader("Input Ulasan")

st.write("""
Masukkan satu kalimat ulasan produk
yang ingin diprediksi sentimennya.
""")

kalimat = st.text_area(
    "Masukkan Ulasan",
    key="testing_kalimat"
)

model_pilih = st.selectbox(
    "Pilih Model",
    list(trained_models.keys())
)

prediksi_btn = st.button(
    "▶ Lakukan Prediksi",
    use_container_width=True
)

# =====================================================
# PROSES PREDIKSI
# =====================================================

if prediksi_btn:

    if kalimat.strip() == "":
        st.warning(
            "Masukkan kalimat ulasan terlebih dahulu."
        )
        st.stop()

    # =================================================
    # RINGKASAN INPUT
    # =================================================

    st.subheader("Ringkasan Input")

    ringkasan_input = pd.DataFrame({

        "Keterangan": [
            "Model yang Digunakan",
            "Jumlah Karakter",
            "Jumlah Kata"
        ],

        "Nilai": [
            model_pilih,
            len(kalimat),
            len(kalimat.split())
        ]
    })

    tampilkan_tabel(
        ringkasan_input,
        height=155,
        key="ringkasan_input_testing",
        compact=True
    )

    st.markdown("---")

    # =================================================
    # PREPROCESSING
    # =================================================

    hasil = preprocessing(kalimat)

    st.session_state.testing_hasil = hasil

    st.subheader("Hasil Preprocessing")

    st.info("""
Kalimat akan melalui tahapan preprocessing yang sama
seperti data latih sehingga model dapat melakukan
prediksi secara konsisten.
""")

    preprocessing_df = pd.DataFrame({

        "Tahapan": [
            "Cleaning",
            "Case Folding",
            "Normalisasi",
            "Stopword Removal",
            "Tokenisasi",
            "Stemming"
        ],

        "Hasil": [

            hasil["cleaning"],
            hasil["lower"],
            hasil["normalisasi"],
            hasil["stopword"],
            ", ".join(hasil["token"]),
            hasil["stemming"]

        ]
    })

    tampilkan_tabel(
        preprocessing_df,
        height=280,
        key="preprocessing_testing",
        compact=True
    )

    st.markdown("---")

    # =================================================
    # TF-IDF
    # =================================================

    st.subheader("Pembobotan TF-IDF")

    X_input = vectorizer.transform(
        [hasil["stemming"]]
    )

    nonzero = X_input.nonzero()[1]

    ringkasan_tfidf = pd.DataFrame({

        "Keterangan": [
            "Jumlah Kata Setelah Stemming",
            "Jumlah Kata Dikenali",
            "Jumlah Seluruh Fitur TF-IDF"
        ],

        "Nilai": [
            len(hasil["token"]),
            len(nonzero),
            len(feature_names)
        ]
    })

    tampilkan_tabel(
        ringkasan_tfidf,
        height=160,
        key="ringkasan_tfidf_testing",
        compact=True
    )

    st.info("""
Setiap kata hasil preprocessing diubah menjadi
bobot TF-IDF.

Semakin besar bobot suatu kata,
semakin besar kontribusinya terhadap
proses klasifikasi sentimen.
""")

    if len(nonzero) == 0:

        st.warning("""
Tidak ada kata yang dikenali oleh
vectorizer TF-IDF.

Kemungkinan seluruh kata pada kalimat
tidak pernah muncul pada data latih.
""")

        st.stop()

    tfidf_df = pd.DataFrame({

        "Kata": [
            feature_names[i]
            for i in nonzero
        ],

        "Bobot TF-IDF": X_input.data

    })

    tfidf_df = (
        tfidf_df
        .sort_values(
            by="Bobot TF-IDF",
            ascending=False
        )
        .reset_index(drop=True)
    )

    tampilkan_tabel(
        tfidf_df,
        height=260,
        key="tfidf_testing",
        compact=True
    )

    st.markdown("---")

    # =================================================
    # PREDIKSI
    # =================================================

    st.subheader("Hasil Prediksi")

    model = trained_models.get(
        model_pilih
    )

    if model is None:

        st.error(
            "Model tidak ditemukan."
        )

        st.stop()

    prediksi = model.predict(
        X_input
    )[0]

    st.session_state.hasil_testing_prediksi = prediksi

    # =================================================
    # PROBABILITAS (jika tersedia)
    # =================================================

    if hasattr(model, "predict_proba"):

        st.markdown("---")
        st.subheader("Probabilitas Prediksi")

        probabilitas = model.predict_proba(X_input)[0]

        prob_df = pd.DataFrame({

            "Kelas": model.classes_,
            "Probabilitas": probabilitas

        })

        prob_df["Probabilitas"] = (
            prob_df["Probabilitas"] * 100
        ).round(2)

        tampilkan_tabel(
            prob_df,
            height=150,
            key="probabilitas_testing",
            compact=True
        )

        kelas_tertinggi = prob_df.loc[
            prob_df["Probabilitas"].idxmax()
        ]

        st.info(
            f"""
Model memberikan probabilitas tertinggi pada kelas
**{kelas_tertinggi['Kelas']}**
sebesar **{kelas_tertinggi['Probabilitas']:.2f}%**.
"""
        )

    # =================================================
    # HASIL PREDIKSI
    # =================================================

    st.markdown("---")
    st.subheader("Hasil Klasifikasi")

    if prediksi == "Positive":

        st.success("🟢 Sentimen Positif")

        st.write("""
Model memprediksi bahwa ulasan memiliki kecenderungan
memberikan persepsi positif terhadap produk.
""")

    elif prediksi == "Negative":

        st.error("🔴 Sentimen Negatif")

        st.write("""
Model memprediksi bahwa ulasan memiliki kecenderungan
memberikan persepsi negatif terhadap produk.
""")

    else:

        st.warning(
            f"Hasil prediksi : {prediksi}"
        )

    # =================================================
    # INTERPRETASI
    # =================================================

    st.markdown("---")
    st.subheader("Interpretasi")

    if prediksi == "Positive":

        interpretasi = (
            "Kalimat mengandung kata-kata yang menunjukkan "
            "kepuasan, apresiasi, atau pengalaman positif "
            "terhadap produk."
        )

    elif prediksi == "Negative":

        interpretasi = (
            "Kalimat mengandung kata-kata yang menunjukkan "
            "ketidakpuasan, kritik, atau pengalaman negatif "
            "terhadap produk."
        )

    else:

        interpretasi = (
            "Model menghasilkan label di luar kelas utama."
        )

    st.info(interpretasi)

    # =================================================
    # KESIMPULAN
    # =================================================

    st.markdown("---")
    st.subheader("Kesimpulan")

    st.success(
        f"""
Model **{model_pilih}** berhasil melakukan klasifikasi
terhadap ulasan yang diberikan.

Hasil akhir menunjukkan bahwa ulasan tersebut
termasuk ke dalam kategori **{prediksi}**.

Prediksi diperoleh melalui tahapan preprocessing,
pembobotan TF-IDF, dan proses klasifikasi
menggunakan model yang telah dilatih sebelumnya.
"""
    )