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
# PREVIEW MATRIX
# ======================================================

def buat_preview_matrix(
    matrix,
    feature_names,
    sentiment,
    jumlah=20
):

    df = pd.DataFrame(

        matrix[:jumlah].toarray(),

        columns=feature_names

    )

    df.insert(

        0,

        "Sentiment",

        sentiment.iloc[:jumlah].values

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

        "Weight": X_train.mean(axis=0).A1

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