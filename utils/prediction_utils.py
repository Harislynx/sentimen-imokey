import pandas as pd


# ======================================================
# PREDIKSI SEMUA MODEL
# ======================================================

def proses_prediksi(
    trained_models,
    X_test,
    y_test,
    X_test_text
):
    """
    Melakukan prediksi seluruh model terhadap data uji.
    Menghasilkan:
    - prediction
    - prediction_df
    - prediction_summary
    """

    prediction = {}
    prediction_df = {}
    prediction_summary = []

    for nama, model in trained_models.items():

        y_pred = model.predict(X_test)

        prediction[nama] = y_pred

        # ------------------------------------------
        # DataFrame hasil prediksi
        # ------------------------------------------

        df = pd.DataFrame({

            "Review":
                pd.Series(X_test_text).reset_index(drop=True)
                if X_test_text is not None else "",

            "Label Asli":
                y_test.reset_index(drop=True),

            "Label Prediksi":
                pd.Series(y_pred).reset_index(drop=True)

        })

        df["Status"] = df.apply(
            lambda x: "✅ Benar"
            if x["Label Asli"] == x["Label Prediksi"]
            else "❌ Salah",
            axis=1
        )

        prediction_df[nama] = df

        benar = (
            df["Status"] == "✅ Benar"
        ).sum()

        salah = (
            df["Status"] == "❌ Salah"
        ).sum()

        prediction_summary.append({

            "Model": nama,
            "Jumlah Data": len(df),
            "Prediksi Benar": benar,
            "Prediksi Salah": salah

        })

    prediction_summary_df = pd.DataFrame(
        prediction_summary
    )

    return {

        "prediction": prediction,
        "prediction_df": prediction_df,
        "prediction_summary": prediction_summary_df

    }


# ======================================================
# RINGKASAN DATASET
# ======================================================

def buat_ringkasan_dataset(
    X_test,
    trained_models
):

    return pd.DataFrame({

        "Keterangan": [

            "Jumlah Data Uji",
            "Jumlah Fitur TF-IDF",
            "Jumlah Model",
            "Representasi Data"

        ],

        "Nilai": [

            X_test.shape[0],
            X_test.shape[1],
            len(trained_models),
            "Sparse Matrix (CSR)"

        ]

    })


# ======================================================
# DAFTAR MODEL
# ======================================================

def buat_dataframe_model(
    trained_models,
    status="Siap"
):

    return pd.DataFrame({

        "Model":
            list(trained_models.keys()),

        "Status":
            [status for _ in trained_models]

    })

# =====================================================
# AMBIL RINGKASAN MODEL
# =====================================================

def ambil_ringkasan_model(
    prediction_summary,
    nama_model
):
    return prediction_summary[
        prediction_summary["Model"] == nama_model
    ]


# =====================================================
# STATUS MODEL
# =====================================================

def tampilkan_status_model(
    trained_models
):
    import streamlit as st

    for nama in trained_models.keys():
        st.success(
            f"✅ {nama} — Prediksi selesai"
        )

# =====================================================
# HITUNG RINGKASAN PREDIKSI
# =====================================================

def hitung_ringkasan_prediksi(df):

    benar = (
        df["Status"] == "✅ Benar"
    ).sum()

    salah = (
        df["Status"] == "❌ Salah"
    ).sum()

    return benar, salah