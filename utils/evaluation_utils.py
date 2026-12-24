import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# =====================================================
# RINGKASAN DATASET
# =====================================================

def buat_ringkasan_dataset(
    X_train,
    X_test,
    hasil_prediksi
):

    return pd.DataFrame({

        "Keterangan": [

            "Jumlah Data Latih",
            "Jumlah Data Uji",
            "Jumlah Model",
            "Jumlah Fitur",
            "Metode Evaluasi"

        ],

        "Nilai": [

            X_train.shape[0],
            X_test.shape[0],
            len(hasil_prediksi),
            X_test.shape[1],
            "Accuracy, Precision, Recall, F1-Score"

        ]

    })


# =====================================================
# PROSES EVALUASI
# =====================================================

def proses_evaluasi_model(
    hasil_prediksi,
    y_test
):

    evaluasi = []
    confusion_data = {}
    classification_data = {}

    labels = sorted(
        pd.Series(y_test)
        .dropna()
        .unique()
    )

    for nama, y_pred in hasil_prediksi.items():

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        precision = precision_score(
            y_test,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )

        evaluasi.append({

            "Model": nama,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1

        })

        confusion_data[nama] = confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        )

        classification_data[nama] = classification_report(
            y_test,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

    evaluation_df = pd.DataFrame(
        evaluasi
    )

    ranking_df = (
        evaluation_df
        .sort_values(
            by=[
                "F1-Score",
                "Accuracy",
                "Precision",
                "Recall"
            ],
            ascending=False
        )
        .reset_index(drop=True)
    )

    ranking_df.insert(
        0,
        "Ranking",
        range(1, len(ranking_df) + 1)
    )

    return {

        "evaluation_df": evaluation_df,
        "confusion_data": confusion_data,
        "classification_data": classification_data,
        "ranking_df": ranking_df

    }

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

def buat_classification_report_df(
    classification_data,
    nama_model
):

    report_df = pd.DataFrame(
        classification_data[nama_model]
    ).transpose()

    report_df.index.name = (
        "Kelas / Average"
    )

    report_df = (
        report_df
        .round(4)
        .reset_index()
    )

    return report_df


# =====================================================
# AMBIL METRIC MODEL
# =====================================================

def ambil_metric_model(
    evaluation_df,
    nama_model
):

    return (
        evaluation_df[
            evaluation_df["Model"] == nama_model
        ]
        .iloc[0]
    )


# =====================================================
# INTERPRETASI F1 SCORE
# =====================================================

def interpretasi_f1(
    f1
):

    if f1 >= 0.90:

        return (
            "memiliki tingkat keseimbangan yang "
            "sangat tinggi antara Precision dan Recall"
        )

    elif f1 >= 0.80:

        return (
            "memiliki tingkat keseimbangan yang "
            "tinggi antara Precision dan Recall"
        )

    elif f1 >= 0.70:

        return (
            "memiliki tingkat keseimbangan yang "
            "cukup baik antara Precision dan Recall"
        )

    elif f1 >= 0.60:

        return (
            "memiliki tingkat keseimbangan yang "
            "sedang antara Precision dan Recall"
        )

    else:

        return (
            "memiliki tingkat keseimbangan yang "
            "rendah antara Precision dan Recall"
        )


# =====================================================
# RINGKASAN AKHIR
# =====================================================

def buat_ringkasan_akhir(
    evaluation_df,
    ranking_df
):

    terbaik = ranking_df.iloc[0]

    return pd.DataFrame({

        "Keterangan": [

            "Jumlah Model",
            "Model Terbaik",
            "F1-Score Macro",
            "Accuracy",
            "Precision Macro",
            "Recall Macro"

        ],

        "Nilai": [

            len(evaluation_df),
            terbaik["Model"],
            round(terbaik["F1-Score"], 4),
            round(terbaik["Accuracy"], 4),
            round(terbaik["Precision"], 4),
            round(terbaik["Recall"], 4)

        ]

    })

