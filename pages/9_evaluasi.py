import streamlit as st
import pandas as pd

from components.aggrid import tampilkan_tabel
from components.charts import (
    tampilkan_grafik_evaluasi,
    tampilkan_confusion_matrix_chart)

from utils.evaluation_utils import (
    buat_ringkasan_dataset,
    proses_evaluasi_model,
    buat_classification_report_df,
    ambil_metric_model,
    buat_ringkasan_akhir,
    interpretasi_f1)


# =====================================================
# HEADER
# =====================================================

st.title("📊 Evaluasi Model")
st.caption("Mengevaluasi performa model menggunakan Accuracy, Precision, Recall, F1-Score, Confusion Matrix, dan Classification Report.")
st.divider()

# =====================================================
# VALIDASI PREDIKSI
# =====================================================

prediction_result = st.session_state.get("prediction_result")
if not isinstance(prediction_result, dict):
    st.warning("Silakan lakukan proses Prediksi terlebih dahulu.")
    st.stop()

# =====================================================
# AMBIL DATA PREDIKSI
# =====================================================

hasil_prediksi = prediction_result.get("prediction")
y_test = prediction_result.get("y_test")
X_test = prediction_result.get("X_test")
trained_models = prediction_result.get("models")

if (not isinstance(hasil_prediksi, dict)
    or y_test is None
    or X_test is None
    or not isinstance(trained_models, dict)
    or len(trained_models) == 0):
    st.warning(
        "Data prediksi belum lengkap. "
        "Silakan jalankan kembali proses Prediksi.")
    st.stop()

# =====================================================
# VALIDASI TF-IDF
# =====================================================

tfidf_data = st.session_state.get("tfidf_data")
if not isinstance(tfidf_data, dict):
    st.warning(
        "Data TF-IDF tidak ditemukan. "
        "Silakan lakukan proses TF-IDF terlebih dahulu.")
    st.stop()

X_train = tfidf_data.get("X_train")
y_train = tfidf_data.get("y_train")

if X_train is None or y_train is None:
    st.warning("Data training TF-IDF tidak lengkap.")
    st.stop()

# =====================================================
# SESSION STATE
# =====================================================

if "evaluasi_selesai" not in st.session_state:
    st.session_state["evaluasi_selesai"] = False

# =====================================================
# CEK HASIL EVALUASI
# =====================================================

evaluation_result = st.session_state.get("evaluation_result")
confusion_data = st.session_state.get("confusion_matrix")
classification_data = st.session_state.get("classification_report")
ranking_result = st.session_state.get("ranking_result")

hasil_evaluasi_lengkap = (
    isinstance(evaluation_result, pd.DataFrame)
    and isinstance(confusion_data, dict)
    and isinstance(classification_data, dict)
    and isinstance(ranking_result, pd.DataFrame))

if hasil_evaluasi_lengkap:
    st.success("✅ Hasil evaluasi ditemukan.")
else:
    st.info(
        "Hasil prediksi berhasil ditemukan. "
        "Silakan jalankan evaluasi.")

# =====================================================
# RINGKASAN DATASET
# =====================================================

col1, col2, col3 = st.columns(3)
col1.metric("Jumlah Data Uji", len(y_test))
col2.metric("Jumlah Model", len(hasil_prediksi))
col3.metric("Jumlah Fitur", X_test.shape[1])
st.markdown("---")

ringkasan = buat_ringkasan_dataset(X_train, X_test, hasil_prediksi)
tampilkan_tabel(ringkasan, height=228, key="ringkasan_evaluasi", compact=True)
st.markdown("---")

st.write("""
Tahap evaluasi dilakukan untuk mengetahui performa masing-masing
algoritma klasifikasi berdasarkan hasil prediksi terhadap data uji.

Model yang dievaluasi:

1. Naïve Bayes
2. Support Vector Machine (SVM)
3. K-Nearest Neighbor (KNN)
4. Decision Tree""")

# =====================================================
# TOMBOL EVALUASI
# =====================================================

jalankan = st.button("▶ Jalankan Evaluasi", use_container_width=True)

if jalankan:

    # -------------------------------------------------
    # Hapus hasil evaluasi lama
    # -------------------------------------------------

    for key in [
        "evaluation_result",
        "confusion_matrix",
        "classification_report",
        "ranking_result",
        "cross_validation_result"]:
        st.session_state.pop(key, None)
    st.session_state["evaluasi_selesai"] = True

# =====================================================
# PROSES EVALUASI
# =====================================================

if st.session_state["evaluasi_selesai"]:
    evaluation_result = st.session_state.get("evaluation_result")
    if not isinstance(evaluation_result, pd.DataFrame):
        status = st.empty()
        status.info("Melakukan evaluasi model...")
        hasil = proses_evaluasi_model(hasil_prediksi, y_test)
        st.session_state["evaluation_result"] = hasil["evaluation_df"]
        st.session_state["confusion_matrix"] = hasil["confusion_data"]
        st.session_state["classification_report"] = hasil["classification_data"]
        st.session_state["ranking_result"] = hasil["ranking_df"]
        status.success("✅ Evaluasi model berhasil dilakukan.")

# =====================================================
# AMBIL HASIL EVALUASI
# =====================================================

evaluation_df = st.session_state.get("evaluation_result")
confusion_data = st.session_state.get("confusion_matrix", {})
classification_data = st.session_state.get("classification_report", {})
ranking_df = st.session_state.get("ranking_result")
cross_validation_result = st.session_state.get("cross_validation_result")

if not isinstance(evaluation_df, pd.DataFrame):
    st.info(
        "Hasil evaluasi akan ditampilkan setelah "
        "proses evaluasi dijalankan.")
    st.stop()
if (not confusion_data
    or not classification_data
    or not isinstance(ranking_df, pd.DataFrame)):
    st.warning(
        "Hasil evaluasi belum lengkap. "
        "Silakan jalankan evaluasi kembali.")
    st.stop()

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📑 Dataset",
    "⚙️ Proses Evaluasi",
    "📊 Confusion Matrix",
    "📈 Hasil Evaluasi",
    "📉 Perbandingan",
    "🏆 Ranking",
    "✅ Siap Testing",])
    #"🔁 Cross Validation"

# =====================================================
# TAB 1
# =====================================================

with tab1:
    st.subheader("📑 Dataset Evaluasi")
    col1, col2, col3 = st.columns(3)
    col1.metric("Data Latih", X_train.shape[0])
    col2.metric("Data Uji", X_test.shape[0])
    col3.metric("Jumlah Model", len(hasil_prediksi))
    st.markdown("---")

    tampilkan_tabel(ringkasan, height=228, key="dataset_evaluasi", compact=True)
    st.markdown("---")

    st.info("""
    Data uji yang digunakan sama untuk seluruh algoritma.
    Hal ini memungkinkan perbandingan performa antar model
    dilakukan secara objektif.
    """)

# =====================================================
# TAB 2
# =====================================================

with tab2:
    st.subheader("⚙️ Proses Evaluasi Model")
    st.markdown("""
    Evaluasi dilakukan dengan membandingkan label sentimen hasil
    prediksi model dengan label sentimen sebenarnya pada data uji.""")
    st.markdown("---")

    st.write("### Alur Evaluasi")
    st.code("""
    Model Terlatih
            ↓
    Data Uji TF-IDF
            ↓
    Prediksi Model
            ↓
    Label Prediksi
            ↓
    Perbandingan dengan Label Asli
            ↓
    Accuracy
    Precision
    Recall
    F1-Score
            ↓
    Confusion Matrix
    Classification Report
            ↓
    Ranking Model""", language="text")
    st.markdown("---")

    st.write("### Rumus Accuracy")
    st.latex(
        r'''Accuracy=
        \frac{TP+TN}
        {TP+TN+FP+FN}''')
    st.markdown("""
    **Accuracy** menunjukkan proporsi seluruh prediksi
    yang berhasil diklasifikasikan dengan benar.""")
    st.markdown("---")

    st.write("### Rumus Precision")
    st.latex(
        r'''Precision=
        \frac{TP}
        {TP+FP}''')
    st.markdown("""
    Precision menunjukkan ketepatan model ketika
    memberikan prediksi terhadap suatu kelas.""")
    st.markdown("---")

    st.write("### Rumus Recall")
    st.latex(
        r'''Recall=
        \frac{TP}
        {TP+FN}''')
    st.markdown("""
    Recall menunjukkan kemampuan model dalam menemukan
    data yang sebenarnya termasuk ke dalam suatu kelas.""")
    st.markdown("---")

    st.write("### Rumus F1-Score")
    st.latex(
        r'''F1=
        2\times
        \frac{
        Precision\times Recall
        }{
        Precision+Recall
        }''')
    st.markdown("""
    F1-Score merupakan harmonic mean antara Precision
    dan Recall. Dalam penelitian ini digunakan **Macro F1-Score**
    agar performa setiap kelas diberikan bobot yang sama.""")
    st.markdown("---")

    st.success("✅ Seluruh model berhasil dievaluasi.")

# =====================================================
# TAB 3
# =====================================================

with tab3:
    st.subheader("📊 Confusion Matrix")
    st.markdown("""
    Confusion Matrix digunakan untuk melihat distribusi prediksi
    benar dan salah pada setiap kelas sentimen.""")
    st.markdown("---")

    algoritma_cm = st.selectbox("Pilih Model", list(confusion_data.keys()), key="pilih_confusion")
    cm = confusion_data[algoritma_cm]
    # DIAGNOSTIK
    st.write("Tipe CM:", type(cm))
    st.write("Isi CM:", cm)
    tampilkan_confusion_matrix_chart(cm, algoritma_cm)
    st.markdown("---")

    # =================================================
    # DETAIL CONFUSION MATRIX
    # =================================================

    st.write("### Detail Confusion Matrix")
    labels = sorted(pd.Series(y_test).dropna().unique())
    if len(labels) == 2:
        tn, fp, fn, tp = cm.ravel()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("True Negative", int(tn))
            st.metric("False Negative", int(fn))
        with col2:
            st.metric("False Positive", int(fp))
            st.metric("True Positive", int(tp))
    else:
        cm_detail = pd.DataFrame(
            cm,
            index=[f"Asli: {label}" for label in labels],
            columns=[f"Prediksi: {label}" for label in labels])
        tampilkan_tabel(cm_detail.reset_index(), height=220, key="confusion_matrix_detail", compact=True)

# =====================================================
# TAB 4
# =====================================================

with tab4:
    st.subheader("📈 Hasil Evaluasi Model")
    algoritma = st.selectbox("Pilih Model", evaluation_df["Model"].tolist(), key="pilih_model_evaluasi")
    metric = ambil_metric_model(evaluation_df, algoritma)

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)
    col1.metric("Accuracy", f"{metric['Accuracy']:.6f}")
    col2.metric("Precision", f"{metric['Precision']:.6f}")
    col3.metric("Recall", f"{metric['Recall']:.6f}")
    col4.metric("F1-Score", f"{metric['F1-Score']:.6f}")
    st.markdown("---")

    # =================================================
    # CLASSIFICATION REPORT
    # =================================================

    st.write("### Classification Report")
    if algoritma in classification_data:
        report_df = buat_classification_report_df(classification_data, algoritma)
        tampilkan_tabel(report_df, height=228, key="classification_report_table", compact=True)
        csv = report_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 Download Classification Report", data=csv, 
        file_name=(f"classification_report_{algoritma.replace(' ', '_')}.csv" ), mime="text/csv", 
        use_container_width=True, key="download_classification_report")
    st.markdown("---")

    # =================================================
    # INTERPRETASI
    # =================================================

    st.write("### Interpretasi Hasil")
    interpretasi = interpretasi_f1(metric["F1-Score"])
    model_terbaik = ranking_df.iloc[0]
    st.info(
        f"""
    **{algoritma}** memperoleh:

    - Accuracy: **{metric['Accuracy']:.6f}**
    - Precision: **{metric['Precision']:.6f}**
    - Recall: **{metric['Recall']:.6f}**
    - F1-Score: **{metric['F1-Score']:.6f}**

    Nilai F1-Score menunjukkan bahwa model **{interpretasi}**
    dalam melakukan klasifikasi sentimen pada data pengujian.

    Berdasarkan proses evaluasi, model dengan nilai F1-Score
    tertinggi adalah **{model_terbaik['Model']}**
    dengan nilai **{model_terbaik['F1-Score']:.6f}**.""")

# =====================================================
# TAB 5
# =====================================================

with tab5:
    st.subheader("📉 Perbandingan Model")
    st.markdown("""
    Perbandingan dilakukan berdasarkan Accuracy,
    Precision, Recall, dan F1-Score.""")
    st.markdown("---")

    tampilkan_tabel(evaluation_df, height=196, key="evaluasi_model", compact=True)
    st.markdown("---")

    st.write("### Grafik Perbandingan Performa Model")
    tampilkan_grafik_evaluasi(evaluation_df, key="evaluasi_perbandingan_chart")
    st.markdown("---")

    csv = evaluation_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("📥 Download Hasil Evaluasi", data=csv, 
        file_name="evaluasi_model.csv", mime="text/csv", use_container_width=True)

# =====================================================
# TAB 6
# =====================================================

with tab6:
    st.subheader("🏆 Ranking Model")
    st.markdown("""
    Ranking model ditentukan berdasarkan **F1-Score**
    sebagai metrik utama.

    Apabila terdapat nilai F1-Score yang sama,
    maka digunakan **Accuracy** sebagai pembanding,
    kemudian **Precision** dan **Recall** sebagai
    tie breaker.""")
    st.markdown("---")

    tampilkan_tabel(ranking_df, height=196, key="ranking_model", compact=True)
    st.markdown("---")

    terbaik = ranking_df.iloc[0]
    st.success(
        f"""
    ### 🏆 Model Terbaik

    **{terbaik['Model']}**

    - F1-Score: **{terbaik['F1-Score']:.6f}**
    - Accuracy: **{terbaik['Accuracy']:.6f}**
    - Precision: **{terbaik['Precision']:.6f}**
    - Recall: **{terbaik['Recall']:.6f}**""")
    st.markdown("---")

    csv = ranking_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("📥 Download Ranking Model",data=csv, 
        file_name="ranking_model.csv", mime="text/csv", use_container_width=True)

# =====================================================
# TAB 7
# =====================================================

with tab7:
    st.subheader("✅ Model Siap Testing")
    terbaik = ranking_df.iloc[0]
    col1, col2 = st.columns(2)
    col1.metric("Model Terbaik", terbaik["Model"])
    col2.metric("F1-Score", f"{terbaik['F1-Score']:.4f}")
    st.markdown("---")

    ringkasan_akhir = buat_ringkasan_akhir(evaluation_df, ranking_df)
    tampilkan_tabel(ringkasan_akhir, height=262, key="ringkasan_evaluasi_akhir", compact=True)
    st.markdown("---")

    st.write("""
    Berdasarkan hasil evaluasi, model dengan nilai
    F1-Score tertinggi dipilih sebagai model terbaik.

    Model tersebut selanjutnya digunakan pada tahap
    Testing Model untuk melakukan prediksi terhadap
    ulasan baru dari pengguna.""")

    st.success("➡️ Model terbaik siap digunakan pada tahap Testing Model.")


# # =====================================================
# # TAB 8
# # =====================================================

# with tab8:

#     st.subheader(
#         "🔁 Stratified 5-Fold Cross Validation"
#     )


#     st.markdown("""
# Stratified 5-Fold Cross Validation digunakan untuk
# mengetahui kestabilan performa model pada beberapa
# pembagian data training.

# Stratifikasi digunakan agar proporsi kelas sentimen
# tetap relatif terjaga pada setiap fold.

# Metrik Precision, Recall, dan F1-Score dihitung
# menggunakan **Macro Average**.
# """)


#     st.markdown("---")


#     # =================================================
#     # TOMBOL CV
#     # =================================================

#     jalankan_cv = st.button(
#         "▶ Jalankan Cross Validation",
#         use_container_width=True,
#         key="jalankan_cross_validation"
#     )


#     if jalankan_cv:

#         status_cv = st.empty()

#         hasil_cv = []


#         # ---------------------------------------------
#         # STRATIFIED K-FOLD
#         # ---------------------------------------------

#         skf = StratifiedKFold(
#             n_splits=5,
#             shuffle=True,
#             random_state=30
#         )


#         # ---------------------------------------------
#         # SCORING
#         # ---------------------------------------------

#         scoring_macro = {
#             "accuracy": "accuracy",
#             "precision_macro": "precision_macro",
#             "recall_macro": "recall_macro",
#             "f1_macro": "f1_macro"
#         }


#         # ---------------------------------------------
#         # CROSS VALIDATION
#         # ---------------------------------------------

#         for nama, model in trained_models.items():

#             status_cv.info(
#                 f"Melakukan Cross Validation: {nama}..."
#             )


#             # Clone model agar CV tidak menggunakan
#             # state hasil training sebelumnya.
#             model_cv = clone(model)


#             scores = cross_validate(
#                 model_cv,
#                 X_train,
#                 y_train,
#                 cv=skf,
#                 scoring=scoring_macro,
#                 n_jobs=-1,
#                 return_train_score=False
#             )


#             hasil_cv.append({
#                 "Model": nama,
#                 "Accuracy": scores[
#                     "test_accuracy"
#                 ].mean(),
#                 "Precision": scores[
#                     "test_precision_macro"
#                 ].mean(),
#                 "Recall": scores[
#                     "test_recall_macro"
#                 ].mean(),
#                 "F1-Score": scores[
#                     "test_f1_macro"
#                 ].mean()
#             })


#         # ---------------------------------------------
#         # DATAFRAME CV
#         # ---------------------------------------------

#         cv_df = pd.DataFrame(
#             hasil_cv
#         )


#         # ---------------------------------------------
#         # RANKING CV
#         # ---------------------------------------------

#         cv_ranking = (
#             cv_df
#             .sort_values(
#                 by=[
#                     "F1-Score",
#                     "Accuracy",
#                     "Precision",
#                     "Recall"
#                 ],
#                 ascending=False
#             )
#             .reset_index(drop=True)
#         )


#         cv_ranking.insert(
#             0,
#             "Ranking",
#             range(
#                 1,
#                 len(cv_ranking) + 1
#             )
#         )


#         # ---------------------------------------------
#         # SIMPAN
#         # ---------------------------------------------

#         st.session_state[
#             "cross_validation_result"
#         ] = cv_ranking


#         status_cv.success(
#             "✅ Stratified 5-Fold Cross Validation selesai."
#         )


#     # =================================================
#     # AMBIL HASIL CV
#     # =================================================

#     cv_df = st.session_state.get(
#         "cross_validation_result"
#     )


#     if isinstance(cv_df, pd.DataFrame):

#         st.markdown("---")


#         st.write(
#             "### Hasil Cross Validation"
#         )


#         tampilkan_tabel(
#             cv_df,
#             height=220,
#             key="cv_evaluasi",
#             compact=True
#         )


#         st.markdown("---")


#         st.write(
#             "### Grafik Perbandingan Cross Validation"
#         )


#         # Grafik menggunakan dataframe tanpa ranking
#         cv_chart_df = cv_df.drop(
#             columns=["Ranking"],
#             errors="ignore"
#         )


#         tampilkan_grafik_evaluasi(
#             cv_chart_df,
#             key="cv_perbandingan_chart"
#         )


#         st.markdown("---")


#         terbaik_cv = cv_df.iloc[0]


#         st.success(
#             f"""
# ### 🏆 Model Terbaik Cross Validation

# **{terbaik_cv['Model']}**

# - F1-Score Macro: **{terbaik_cv['F1-Score']:.6f}**
# - Accuracy: **{terbaik_cv['Accuracy']:.6f}**
# - Precision Macro: **{terbaik_cv['Precision']:.6f}**
# - Recall Macro: **{terbaik_cv['Recall']:.6f}**
# """
#         )


#         st.markdown("---")


#         csv_cv = cv_df.to_csv(
#             index=False
#         ).encode("utf-8-sig")


#         st.download_button(
#             "📥 Download Hasil Cross Validation",
#             data=csv_cv,
#             file_name="cross_validation_model.csv",
#             mime="text/csv",
#             use_container_width=True,
#             key="download_cross_validation"
#         )

#     else:

#         st.info(
#             "Cross Validation belum dijalankan. "
#             "Klik tombol **▶ Jalankan Cross Validation** "
#             "untuk memulai."
#         )