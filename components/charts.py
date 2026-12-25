import matplotlib
matplotlib.use("Agg")

import streamlit as st
import pandas as pd
import altair as alt
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import ConfusionMatrixDisplay

# ======================================================
# GRAFIK TF-IDF
# ======================================================

def tampilkan_grafik_tfidf(
    df,
    height=390,
    key="tfidf_chart"
):
    """
    Menampilkan grafik batang 20 kata dengan bobot TF-IDF tertinggi.
    """

    # --------------------------------------------------
    # Salin data
    # --------------------------------------------------

    data = df.copy()

    # Pastikan hanya data yang dibutuhkan
    data = data[["Term", "Weight"]].copy()

    # Urutkan dari bobot terbesar
    data = data.sort_values(
        by="Weight",
        ascending=False
    )

    # --------------------------------------------------
    # Warna tema IMOKEY
    # --------------------------------------------------

    bar_color = "#4151E6"
    text_color = "#5B4641"
    grid_color = "#E8F4F2"

    # --------------------------------------------------
    # CSS Container
    # --------------------------------------------------

    st.markdown("""
    <style>

    .st-key-tfidf_chart_container {
        border: 2px solid #5B4641;
        border-radius: 12px;
        background-color: #FFFFFF;
        padding: 12px 14px 8px 14px;
        margin: 8px 0 12px 0;
        box-sizing: border-box;
    }

    .st-key-tfidf_chart_container > div {
        width: 100%;
    }

    </style>
    """, unsafe_allow_html=True)

    # --------------------------------------------------
    # Container
    # --------------------------------------------------

    with st.container(key="tfidf_chart_container"):

        # --------------------------------------------------
        # Grafik batang
        # --------------------------------------------------

        chart = (
            alt.Chart(data)
            .mark_bar(
                color=bar_color,
                cornerRadiusTopLeft=5,
                cornerRadiusTopRight=5,
                size=30
            )
            .encode(

                # ==========================================
                # X AXIS
                # ==========================================

                x=alt.X(
                    "Term:N",
                    sort="-y",
                    title="Kata",
                    axis=alt.Axis(
                        labelAngle=-55,
                        labelFont="Arial",
                        labelFontSize=12,
                        labelColor=text_color,
                        titleFont="Arial",
                        titleFontSize=13,
                        titleFontWeight="bold",
                        titleColor=text_color,
                        labelLimit=90,
                        labelPadding=6,
                        titlePadding=10,
                        tickColor=text_color,
                        domainColor=text_color
                    )
                ),

                # ==========================================
                # Y AXIS
                # ==========================================

                y=alt.Y(
                    "Weight:Q",
                    title="Rata-rata Bobot TF-IDF",
                    scale=alt.Scale(
                        domain=[
                            0,
                            float(data["Weight"].max()) * 1.15
                        ]
                    ),
                    axis=alt.Axis(
                        format=".3f",
                        labelFont="Arial",
                        labelFontSize=12,
                        labelColor=text_color,
                        titleFont="Arial",
                        titleFontSize=13,
                        titleFontWeight="bold",
                        titleColor=text_color,
                        titlePadding=10,
                        tickColor=text_color,
                        domainColor=text_color
                    )
                ),

                # ==========================================
                # TOOLTIP
                # ==========================================

                tooltip=[
                    alt.Tooltip(
                        "Term:N",
                        title="Kata"
                    ),
                    alt.Tooltip(
                        "Weight:Q",
                        title="Bobot TF-IDF",
                        format=".6f"
                    )
                ]
            )
        )

        # --------------------------------------------------
        # Label nilai
        # --------------------------------------------------

        labels = (
            alt.Chart(data)
            .mark_text(
                dy=-8,
                font="Arial",
                fontSize=11,
                fontWeight=600,
                color=text_color
            )
            .encode(
                x=alt.X(
                    "Term:N",
                    sort="-y"
                ),
                y=alt.Y(
                    "Weight:Q"
                ),
                text=alt.Text(
                    "Weight:Q",
                    format=".4f"
                )
            )
        )

        # --------------------------------------------------
        # Gabungkan
        # --------------------------------------------------

        final_chart = (
            (chart + labels)
            .properties(
                height=height
            )
            .configure_view(
                strokeOpacity=0
            )
            .configure_axis(
                gridColor=grid_color,
                gridWidth=1,
                domainColor=text_color,
                tickColor=text_color
            )
        )

        st.altair_chart(
            final_chart,
            use_container_width=True
        )
    
# ======================================================
# GRAFIK EVALUASI MODEL
# ======================================================

def tampilkan_grafik_evaluasi(
    df,
    height=390,
    key="evaluasi_chart"
):

    # --------------------------------------------------
    # Salin data agar DataFrame asli tidak berubah
    # --------------------------------------------------

    data = df.copy()

    # --------------------------------------------------
    # Ubah format menjadi long format
    # --------------------------------------------------

    data_long = data.melt(
        id_vars="Model",
        value_vars=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        var_name="Metrik",
        value_name="Nilai"
    )

    # --------------------------------------------------
    # Urutan metrik
    # --------------------------------------------------

    metric_order = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    # --------------------------------------------------
    # Warna tema IMOKEY
    # --------------------------------------------------

    metric_colors = [
        "#4151E6",  # Accuracy
        "#6674EA",  # Precision
        "#8B96EF",  # Recall
        "#B0B8F4"   # F1-Score
    ]

    # --------------------------------------------------
    # CSS Container
    # --------------------------------------------------

    container_key = (
        f"{key}_container"
        if key
        else "evaluasi_chart_container"
    )

    st.markdown(
        f"""
        <style>

        .st-key-{container_key} {{
            border: 2px solid #5B4641;
            border-radius: 12px;
            background-color: #FFFFFF;
            padding: 12px 14px 8px 14px;
            margin: 8px 0 12px 0;
            box-sizing: border-box;
        }}

        .st-key-{container_key} > div {{
            width: 100%;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # Container
    # --------------------------------------------------

    with st.container(
        key=container_key
    ):

        # --------------------------------------------------
        # Grafik batang
        # --------------------------------------------------

        chart = (
            alt.Chart(data_long)
            .mark_bar(
                size=35,
                cornerRadiusTopLeft=5,
                cornerRadiusTopRight=5
            )
            .encode(

                # ==========================================
                # X AXIS
                # ==========================================

                x=alt.X(
                    "Model:N",
                    title="Model",
                    sort=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelFont="Arial",
                        labelFontSize=12,
                        labelColor="#5B4641",
                        titleFont="Arial",
                        titleFontSize=13,
                        titleFontWeight="bold",
                        titleColor="#5B4641",
                        labelLimit=140,
                        labelPadding=8,
                        titlePadding=10,
                        tickColor="#5B4641",
                        domainColor="#5B4641"
                    )
                ),

                # ==========================================
                # X OFFSET
                # ==========================================

                xOffset=alt.XOffset(
                    "Metrik:N",
                    sort=metric_order
                ),

                # ==========================================
                # Y AXIS
                # ==========================================

                y=alt.Y(
                    "Nilai:Q",
                    title="Nilai",
                    scale=alt.Scale(
                        domain=[0, 1.05]
                    ),
                    axis=alt.Axis(
                        format=".2f",
                        labelFont="Arial",
                        labelFontSize=12,
                        labelColor="#5B4641",
                        titleFont="Arial",
                        titleFontSize=13,
                        titleFontWeight="bold",
                        titleColor="#5B4641",
                        titlePadding=10,
                        tickColor="#5B4641",
                        domainColor="#5B4641"
                    )
                ),

                # ==========================================
                # WARNA METRIK
                # ==========================================

                color=alt.Color(
                    "Metrik:N",
                    scale=alt.Scale(
                        domain=metric_order,
                        range=metric_colors
                    ),
                    legend=alt.Legend(
                        title="Metrik Evaluasi",
                        orient="top",
                        direction="horizontal",
                        titleFont="Arial",
                        titleFontSize=13,
                        titleFontWeight="bold",
                        titleColor="#5B4641",
                        labelFont="Arial",
                        labelFontSize=12,
                        labelColor="#5B4641"
                    )
                ),

                # ==========================================
                # TOOLTIP
                # ==========================================

                tooltip=[
                    alt.Tooltip(
                        "Model:N",
                        title="Model"
                    ),
                    alt.Tooltip(
                        "Metrik:N",
                        title="Metrik"
                    ),
                    alt.Tooltip(
                        "Nilai:Q",
                        title="Nilai",
                        format=".6f"
                    )
                ]
            )
        )

        # --------------------------------------------------
        # Label nilai di atas batang
        # --------------------------------------------------

        labels = (
            alt.Chart(data_long)
            .mark_text(
                dy=-8,
                font="Arial",
                fontSize=11,
                fontWeight=600,
                color="#5B4641"
            )
            .encode(

                x=alt.X(
                    "Model:N",
                    sort=None
                ),

                xOffset=alt.XOffset(
                    "Metrik:N",
                    sort=metric_order,
                    scale=alt.Scale(
                        paddingInner=0.25,
                        paddingOuter=0.15
                    )
                ),

                y=alt.Y(
                    "Nilai:Q"
                ),

                text=alt.Text(
                    "Nilai:Q",
                    format=".4f"
                )
            )
        )

        # --------------------------------------------------
        # Gabungkan grafik + label
        # --------------------------------------------------

        final_chart = (
            (chart + labels)
            .properties(
                height=height
            )
            .configure_view(
                strokeOpacity=0
            )
            .configure_axis(
                gridColor="#E8F4F2",
                gridWidth=1,
                domainColor="#5B4641",
                tickColor="#5B4641"
            )
        )

        # --------------------------------------------------
        # Tampilkan grafik
        # --------------------------------------------------

        st.altair_chart(
            final_chart,
            use_container_width=True
        )

def tampilkan_confusion_matrix_chart(cm, algoritma_cm):
    st.write("FUNGSI CONFUSION MATRIX TERPANGGIL")
    """
    Menampilkan grafik Confusion Matrix.
    """

    fig, ax = plt.subplots(
        figsize=(4.0, 4.0),
        dpi=100
    )
    st.write("FIGURE BERHASIL DIBUAT")

    # --------------------------------------------------
    # Warna IMOKEY
    # --------------------------------------------------

    cmap_imokey = LinearSegmentedColormap.from_list(
        "imokey",
        [
            "#DCE5FF",
            "#AFC2FF",
            "#7189F0",
            "#4151E6"
        ]
    )
    cm = cm.astype(int)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    disp.plot(
        ax=ax,
        cmap=cmap_imokey,
        colorbar=False,
        values_format="d"
    )
    st.write("CONFUSION MATRIX SELESAI DIPLOT")

    # --------------------------------------------------
    # Judul
    # --------------------------------------------------

    ax.set_title(
        algoritma_cm,
        fontsize=12,
        fontweight="bold",
        color="#4151E6",
        pad=12
    )

    ax.set_xlabel(
        "Prediksi",
        fontsize=10,
        color="#5B4641"
    )

    ax.set_ylabel(
        "Aktual",
        fontsize=10,
        color="#5B4641"
    )

    ax.tick_params(
        axis="both",
        labelsize=9,
        colors="#5B4641"
    )

    ax.grid(False)

    # --------------------------------------------------
    # Hilangkan border matplotlib
    # --------------------------------------------------

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    plt.tight_layout()

    # --------------------------------------------------
    # CSS Container
    # --------------------------------------------------

    container_key = "confusion_matrix_chart_container"

    st.markdown(
        f"""
        <style>

        .st-key-{container_key} {{
            width: 480px !important;
            max-width: 480px !important;
            height: 480px !important;
            min-height: 430px !important;

            margin: 10px auto !important;
            padding: 12px !important;

            border: 2px solid #5B4641 !important;
            border-radius: 12px !important;

            background-color: #FFFFFF !important;

            box-sizing: border-box !important;
        }}

        .st-key-{container_key} > div {{
            width: 100% !important;
            max-width: 100% !important;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )

    with st.container(key=container_key):
        import io

        buffer = io.BytesIO()
        fig.savefig(
            buffer,
            format="png",
            dpi=150,
            bbox_inches="tight"
        )
        buffer.seek(0)

        st.image(
            buffer,
            use_container_width=True
        )

    plt.close(fig)