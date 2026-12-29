import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# ======================================================
# PROSES TF-IDF
# ======================================================

def proses_tfidf(
    X_train_text,
    X_test_text,
    min_df=2
):
    """
    Membentuk TF-IDF menggunakan data latih,
    kemudian mentransformasikan data uji.
    """

    vectorizer = TfidfVectorizer(
        encoding="utf-8",
        decode_error="replace",
        min_df=min_df
    )

    X_train = vectorizer.fit_transform(
        X_train_text
    )

    X_test = vectorizer.transform(
        X_test_text
    )

    feature_names = (
        vectorizer
        .get_feature_names_out()
    )

    vocabulary = pd.DataFrame({
        "Index": range(len(feature_names)),
        "Term": feature_names
    })

    return {
        "vectorizer": vectorizer,
        "X_train": X_train,
        "X_test": X_test,
        "feature_names": feature_names,
        "vocabulary": vocabulary
    }


# ======================================================
# RINGKASAN
# ======================================================

def buat_ringkasan(
    X_train,
    X_test,
    feature_names
):

    return pd.DataFrame({

        "Keterangan": [
            "Metode Pembobotan",
            "Jumlah Data Latih",
            "Jumlah Data Uji",
            "Jumlah Vocabulary",
            "Jumlah Fitur",
            "Representasi Data"
        ],

        "Nilai": [
            "TF-IDF",
            X_train.shape[0],
            X_test.shape[0],
            len(feature_names),
            X_train.shape[1],
            "Sparse Matrix (CSR)"
        ]

    })


# ======================================================
# PREVIEW MATRIX TF-IDF LAMA
# ======================================================

def buat_preview_matrix(
    matrix,
    feature_names,
    sentiment,
    jumlah=20
):
    """
    Menampilkan preview matriks TF-IDF
    dengan dokumen sebagai baris dan term sebagai kolom.
    """

    df = pd.DataFrame(
        matrix[:jumlah].toarray(),
        columns=feature_names
    )

    df.insert(
        0,
        "Sentiment",
        sentiment.iloc[:jumlah].values
    )
    df = df.round(3)
    return df


# ======================================================
# PREVIEW MATRIX TRANSPOSE
# ======================================================

def buat_preview_matrix_transpose(
    matrix,
    feature_names,
    jumlah_dokumen=10,
    jumlah_term=15
):
    """
    Membuat preview matriks TF-IDF dengan:
    - Baris sebagai term
    - Kolom sebagai dokumen
    """

    # Membatasi jumlah dokumen
    n_docs = min(
        jumlah_dokumen,
        matrix.shape[0]
    )

    matrix_sample = matrix[:n_docs, :]

    # Menghitung total bobot setiap term
    total_weight = matrix_sample.sum(
        axis=0
    ).A1

    # Memilih term dengan total bobot tertinggi
    n_terms = min(
        jumlah_term,
        matrix.shape[1]
    )

    selected_indices = (
        total_weight.argsort()[::-1][:n_terms]
    )

    # Mengubah orientasi matriks
    preview_matrix = (
        matrix_sample[:, selected_indices]
        .T
        .toarray()
    )

    # Membuat nama kolom dokumen
    kolom_dokumen = [
        f"Dokumen {i + 1}"
        for i in range(n_docs)
    ]

    # Membentuk DataFrame
    df = pd.DataFrame(
        preview_matrix,
        columns=kolom_dokumen
    )

    # Menambahkan nama term
    df.insert(
        0,
        "Term",
        feature_names[selected_indices]
    )

    return df

# ======================================================
# TOP TF-IDF
# ======================================================

def buat_top_tfidf(
    X_train,
    feature_names,
    top_n=20
):

    tfidf_mean = pd.DataFrame({

        "Term": feature_names,

        "Weight": X_train.mean(
            axis=0
        ).A1

    })

    tfidf_mean = (
        tfidf_mean
        .sort_values(
            by="Weight",
            ascending=False
        )
        .reset_index(drop=True)
    )

    top = tfidf_mean.head(top_n)

    return tfidf_mean, top
