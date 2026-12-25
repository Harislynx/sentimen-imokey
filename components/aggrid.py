import streamlit as st
import pandas as pd
import altair as alt
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import ConfusionMatrixDisplay
from st_aggrid import AgGrid, GridOptionsBuilder

# ======================================================
# Untuk tabel
# ======================================================
def tampilkan_tabel(df, height=400, key=None, compact=False, auto_height=True):

    df = df.copy()
    if key is None:
        key = f"grid_{abs(hash(tuple(df.columns)))}_{len(df)}"
    gb = GridOptionsBuilder.from_dataframe(df)
    
    # Sembunyikan auto_unique_id jika dibuat oleh AgGrid
    gb.configure_column(
        "::auto_unique_id::",
        hide=True
    )

    gb.configure_default_column(
        sortable=True,
        filter=True,
        resizable=True,
    )

    # ============================================
    # PAGINATION / PILIH HALAMAN
    # ============================================

    gb.configure_pagination(
        enabled=True,
        paginationAutoPageSize=False,
        paginationPageSize=20,
    )

    # ============================================
    # Tabel TF-IDF
    # ============================================

    if "Sentiment" in df.columns and len(df.columns) > 20:

        for col in df.columns:

            if col == "Sentiment":
                gb.configure_column(
                    col,
                    headerName="Sentiment",
                    width=110,
                    minWidth=110,
                    maxWidth=140,
                    wrapHeaderText=True,
                    autoHeaderHeight=True,
                )

            else:
                gb.configure_column(
                    col,
                    headerName=str(col),
                    width=110,
                    minWidth=90,
                    maxWidth=150,
                    wrapHeaderText=True,
                    autoHeaderHeight=True,
                )
    
    # ============================================
    # Tabel TF-IDF
    # ============================================

    if "Term" in df.columns:
        gb.configure_column(
            "Term",
            flex=1,
            minWidth=180,
            wrapText=True,
            autoHeight=True,
        )

    if "Weight" in df.columns:
        gb.configure_column(
            "Weight",
            flex=1,
            minWidth=180,
            type=["numericColumn"],
            valueFormatter="params.value != null ? Number(params.value).toFixed(4) : ''",
        )

    if "No" in df.columns:
        gb.configure_column(
            "No",
            width=70,
            minWidth=60,
            maxWidth=80,
            type=["numericColumn"],
        )

    if "Vocabulary" in df.columns:
        gb.configure_column(
            "Vocabulary",
            flex=1,
            minWidth=180,
            wrapText=True,
            autoHeight=True,
        )

    if "Keterangan" in df.columns:
        gb.configure_column(
            "Keterangan",
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Nilai" in df.columns:
        gb.configure_column(
            "Nilai",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "No" in df.columns and "Vocabulary" in df.columns:

        gb.configure_column(
            "No",
            width=70,
            minWidth=60,
            maxWidth=80,
        )

        gb.configure_column(
            "Vocabulary",
            flex=1,
            minWidth=220,
            wrapText=True,
            autoHeight=True,
        )

    # ============================================
    # Tabel Split Data
    # ============================================

    if "Training" in df.columns:
        gb.configure_column(
            "Training",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Testing" in df.columns:
        gb.configure_column(
            "Testing",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Total" in df.columns:
        gb.configure_column(
            "Total",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    # ============================================
    # Tabel Ringkasan Pelatihan Model
    # ============================================

    if "Model" in df.columns:
        gb.configure_column(
            "Model",
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Status" in df.columns:
        gb.configure_column(
            "Status",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    # ============================================
    # Tabel Prediksi
    # ============================================

    if "Jumlah Data" in df.columns:
        gb.configure_column(
            "Jumlah Data",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Prediksi Benar" in df.columns:
        gb.configure_column(
            "Prediksi Benar",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Prediksi Salah" in df.columns:
        gb.configure_column(
            "Prediksi Salah",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Label Asli" in df.columns:
        gb.configure_column(
            "Label Asli",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Label Prediksi" in df.columns:
        gb.configure_column(
            "Label Prediksi",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Review" in df.columns:
        gb.configure_column(
            "Review",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=True,
        )

    # ============================================
    # Tabel Perbandingan Model
    # ============================================

    if "Model" in df.columns:
        gb.configure_column(
            "Model",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Accuracy" in df.columns:
        gb.configure_column(
            "Accuracy",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Precision" in df.columns:
        gb.configure_column(
            "Precision",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Recall" in df.columns:
        gb.configure_column(
            "Recall",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "F1-Score" in df.columns:
        gb.configure_column(
            "F1-Score",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    # ============================================
    # Tabel Ranking Model
    # ============================================

    if "Ranking" in df.columns:
        gb.configure_column(
            "Ranking",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Model" in df.columns:
        gb.configure_column(
            "Model",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Accuracy" in df.columns:
        gb.configure_column(
            "Accuracy",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Precision" in df.columns:
        gb.configure_column(
            "Precision",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Recall" in df.columns:
        gb.configure_column(
            "Recall",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "F1-Score" in df.columns:
        gb.configure_column(
            "F1-Score",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    # ============================================
    # Tabel Evaluasi Model
    # ============================================

    if "Model" in df.columns:
        gb.configure_column(
            "Model",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "precision" in df.columns:
        gb.configure_column(
            "precision",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "recall" in df.columns:
        gb.configure_column(
            "recall",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "f1-score" in df.columns:
        gb.configure_column(
            "f1-score",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "support" in df.columns:
        gb.configure_column(
            "support",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Label Prediksi" in df.columns:
        gb.configure_column(
            "Label Prediksi",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Negative" in df.columns:
        gb.configure_column(
            "Negative",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Positive" in df.columns:
        gb.configure_column(
            "Positive",
            flex=1,
            minWidth=140,
            wrapText=True,
            autoHeight=True,
        )

    if "Kelas / Average" in df.columns:
        gb.configure_column(
            "Kelas / Average",
        )

    if "Ranking" in df.columns:
        gb.configure_column(
            "Ranking",
            width=90,
        )


    # ============================================
    # Tabel Distribusi TF-IDF
    # ============================================

    if "Sentiment" in df.columns and "Jumlah" in df.columns:
        gb.configure_column(
            "Sentiment",
            flex=1,
            minWidth=150,
        )

        gb.configure_column(
            "Jumlah",
            flex=1,
            minWidth=150,
        )

    # ============================================
    # Atur lebar kolom
    # ============================================

    if "review" in df.columns:
        gb.configure_column(
            "review",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=False,
        )

    if "user_id" in df.columns:
        gb.configure_column(
            "user_id",
            width=90,
            wrapText=True,
            autoHeight=True,
        )

    if "rating" in df.columns:
        gb.configure_column(
            "rating",
            width=80,
        )

    if "username" in df.columns:
        gb.configure_column(
            "username",
            width=100,
        )

    if "date" in df.columns:
        gb.configure_column(
            "date",
            width=110,
        )

    # ============================================
    # Tabel Cleaning
    # ============================================

    if "review_clean" in df.columns:
        gb.configure_column(
            "review_clean",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=True,
        )

    if "review_lower" in df.columns:
        gb.configure_column(
            "review_lower",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=False,
        )
    # ============================================
    # Tabel Preprocessing
    # ============================================

    if "review_normtext" in df.columns:
        gb.configure_column(
            "review_normtext",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=True,
        )

    if "Kata_Tidak_Baku" in df.columns:
        gb.configure_column(
            "Kata_Tidak_Baku",
            flex=3,
            minWidth=200,
            wrapText=True,
            autoHeight=True,
        )

    if "Kata_Baku" in df.columns:
        gb.configure_column(
            "Kata_Baku",
            flex=3,
            minWidth=200,
            wrapText=True,
            autoHeight=True,
        )

    if "review_stopword" in df.columns:
        gb.configure_column(
            "review_stopword",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=True,
        )

    if "review_token" in df.columns:
        gb.configure_column(
            "review_token",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=True,
        )

    if "review_stemming" in df.columns:
        gb.configure_column(
            "review_stemming",
            flex=3,
            minWidth=350,
            wrapText=True,
            autoHeight=False,
        )

    if "Sentiment" in df.columns:
        gb.configure_column(
            "Sentiment",
            width=148,
        )
        
    # ============================================
    if compact:
        row_height = 33
        header_height = 30
    else:
        row_height = 55
        header_height = 32

    gb.configure_grid_options(
        rowHeight=row_height,
        headerHeight=header_height,
        enableCellTextSelection=True,
        suppressRowClickSelection=False,
    )

    custom_css = {

        # ============================================
        # CONTAINER
        # ============================================

        # Container
        ".ag-root-wrapper": {
            "border": "2px solid #5B4641",
            "border-radius": "10px",
            "overflow": "hidden",
        },
        # ============================================
        # HEADER
        # ============================================

        # Header
        ".ag-header": {
            "background-color": "#4151E6",
            "border-bottom": "2px solid #5B4641",
        },

        ".ag-header-cell": {
            "background-color": "#4151E6",
            "color": "white",
            "font-weight": "700",
            "font-size": "14px",
            "border-right": "1px solid rgba(255,255,255,0.15)",
        },

        ".ag-header-cell-text": {
            "color": "white",
        },

        # ============================================
        # ISI TABEL
        # ============================================

        # Isi tabel
        ".ag-row": {
            "background-color": "#FFFFFF",
            "color": "#5B4641",
            "font-size": "13px",
        },

        # Zebra row
        # Baris ganjil
        ".ag-row:nth-child(odd)": {
            "background-color": "#FFFFFF",
        },

        # Baris genap
        ".ag-row:nth-child(even)": {
            "background-color": "#E8F4F2",
        },

        # Hover
        ".ag-row-hover": {
            "background-color": "#C2DAFF !important",
        },

        # Border sel
        ".ag-cell": {
            "border-right": "1px solid #EFEFEF",
            "border-bottom": "1px solid #EFEFEF",
        },

        # ============================================
        # PAGINATION
        # ============================================

        # Background pagination
        ".ag-paging-panel": {
            "background-color": "#4151E6",
            "color": "white",
            "border-top": "2px solid #5B4641",
            "font-weight": "700",
        },

        # Tulisan "Page Size" → putih + tebal
        ".ag-paging-page-size": {
            "color": "white !important",
            "font-weight": "700 !important",
        },

        # Kotak Page Size
        ".ag-paging-page-size .ag-picker-field-wrapper": {
            "background-color": "#FFFFFF !important",
            "border": "1px solid #5B4641 !important",
            "border-radius": "6px !important",
            "font-weight": "700 !important",
        },

        # Angka Page Size (20) → coklat + tebal
        ".ag-paging-page-size .ag-picker-field-display": {
            "color": "#5B4641 !important",
            "font-weight": "700 !important",
        },

        # Icon dropdown → coklat
        ".ag-paging-page-size .ag-picker-field-button": {
            "color": "#5B4641 !important",
            "font-weight": "700 !important",
        },

        # Tombol halaman → putih + tebal
        ".ag-paging-button": {
            "color": "white !important",
            "font-weight": "700 !important",
            "border-radius": "6px",
        },

        # Hover tombol halaman
        ".ag-paging-button:hover": {
            "background-color": "#6674EA !important",
        },

        # Tombol disabled
        ".ag-paging-button.ag-disabled": {
            "color": "rgba(255,255,255,0.5) !important",
            "font-weight": "700 !important",
        },

        # Informasi jumlah data / halaman → putih + tebal
        ".ag-paging-row-summary-panel": {
            "color": "white !important",
            "font-weight": "700 !important",
        },

        ".ag-paging-description": {
            "color": "white !important",
            "font-weight": "700 !important",
        },

        # ============================================
        # SCROLLBAR
        # ============================================

        # Scrollbar
        ".ag-body-horizontal-scroll": {
            "background": "#FFF9DC",
        },
    }

    # ======================================================
    # Hitung tinggi otomatis
    # ======================================================
    if auto_height:
        estimated_height = header_height + (len(df) * row_height) + 18
        final_height = min(max(estimated_height, 120), height)
    else:
        final_height = height

    grid_options = gb.build()

    AgGrid(
        df,
        gridOptions=grid_options,
        theme="streamlit",
        custom_css=custom_css,
        fit_columns_on_grid_load=False,
        height=height,
        key=key,
    )

