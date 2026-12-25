import streamlit as st

st.set_page_config(
    page_title="Analisis Sentimen IMOKEY",
    page_icon="👜",
    layout="wide",
)

st.markdown("""
<style>

/* =====================================================
   GLOBAL
===================================================== */

.stApp{
    background:#FFF9DC;
    color:#222222;
}

/* Warna teks utama */
p,
label,
li{
    color:#5B4641;
}

/* Span hanya pada area utama */
.main span{
    color:#5B4641;
}

/* =====================================================
   SIDEBAR
===================================================== */

section[data-testid="stSidebar"]{
    background:#4151E6;
    border-right:3px solid #C2DAFF;
}

/* Logo */
section[data-testid="stSidebar"] img{
    display:block;
    margin:auto;
    margin-top:10px;
    margin-bottom:12px;
}

/* Judul Sidebar */
.sidebar-title{
    text-align:center;
    color:white;
    font-size:26px;
    font-weight:700;
    margin-bottom:0;
}

.sidebar-subtitle{
    text-align:center;
    color:#FFF9DC;
    font-size:15px;
    margin-top:4px;
    margin-bottom:20px;
}

/* =====================================================
   NAVIGATION
===================================================== */

div[data-testid="stSidebarNav"]{
    margin-top:15px;
}

/* Hilangkan padding bawaan */
div[data-testid="stSidebarNav"] ul{
    padding-top:0;
}

/* Jarak antar menu */
div[data-testid="stSidebarNav"] li{
    margin-bottom:4px;
}

/* Menu biasa */
div[data-testid="stSidebarNav"] a{

    border-radius:6px;
    padding:4px 18px;

    color:#FFFFFF !important;

    font-size:15px;
    font-weight:600;

    transition:all .25s ease;

}

/* Semua teks & icon menu */
div[data-testid="stSidebarNav"] a *{
    color:#FFFFFF !important;
}

/* Hover */
div[data-testid="stSidebarNav"] a:hover{

    background:#74AEB3;
    border-radius:6px;

}

/* Hover icon & teks */
div[data-testid="stSidebarNav"] a:hover *{
    color:#FFFFFF !important;
}

/* Halaman aktif */
div[data-testid="stSidebarNav"] a[aria-current="page"]{

    background:#FFFFFF;

    border-radius:6px;

    box-shadow:0 2px 8px rgba(0,0,0,.15);

}

/* Icon & teks halaman aktif */
div[data-testid="stSidebarNav"] a[aria-current="page"] *{

    color:#4151E6 !important;

    font-weight:700;

}

/* =====================================================
   JUDUL
===================================================== */

h1{

    color:#4151E6;
    font-weight:700;

}

h2,h3,h4{

    color:#4151E6;

}

/* =====================================================
   CONFUSION MATRIX CARD
===================================================== */

.confusion-matrix-card {
    background: #FFFFFF;
    border: 2px solid #5B4641;
    border-radius: 16px;
    padding: 20px 24px;
    margin: 10px 0 20px 0;
    box-shadow: 0 3px 10px rgba(91, 70, 65, 0.10);
}

/* =====================================================
   CONFUSION MATRIX CARD 2
===================================================== */

div[data-testid="stVerticalBlock"]:has(
    div.confusion-matrix-marker
) {
    border: 2px solid #5B4641 !important;
    border-radius: 16px !important;
    overflow: hidden !important;
    background-color: #FFFFFF !important;
    padding: 18px 20px 12px 20px !important;
    box-shadow: 0 3px 10px rgba(91, 70, 65, 0.10);
}


/* =====================================================
   CARD / METRIC
===================================================== */

div[data-testid="stMetric"]{

    background:white;

    border:2px solid #5B4641;

    border-radius:14px;

    padding:16px;

    box-shadow:0 3px 10px rgba(91,70,65,.12);

}

/* =====================================================
   BUTTON
===================================================== */

.stButton > button{

    background:#4151E6;
    color:white !important;

    border:none;

    border-radius:12px;

    font-weight:600;

    padding:10px 18px;

    box-shadow:0 4px 10px rgba(65,81,230,.25);

    transition:all .2s ease;

}

.stButton > button:hover{

    background:#5B4641;

    color:white !important;

    transform:translateY(-2px);

    box-shadow:0 8px 18px rgba(91,70,65,.25);

}

/* =====================================================
   DOWNLOAD BUTTON
===================================================== */

.stDownloadButton>button{

    background:#74AEB3;

    color:white;

    border:none;

    border-radius:10px;

}

.stDownloadButton>button:hover{

    background:#5B4641;
    color:white;
}

/* =====================================================
   INPUT
===================================================== */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea{

    background:white;

    border:1px solid #5B4641;

    border-radius:8px;

}

/* Selectbox */

div[data-baseweb="select"]{

    background:white;

}

/* =====================================================
   EXPANDER
===================================================== */

.streamlit-expanderHeader{

    background:white;

    border-radius:8px;

}

/* =====================================================
   ALERT
===================================================== */

/* Success */

div[data-testid="stAlert"]{

    border-radius:10px;

}

/* =====================================================
   DATAFRAME
===================================================== */

[data-testid="stDataFrame"]{

    border:2px solid #5B4641;

    border-radius:12px;

    overflow:hidden;

}

/* =====================================================
   TABS
===================================================== */

button[data-baseweb="tab"]{

    font-weight:600;

}

button[data-baseweb="tab"][aria-selected="true"]{

    color:#5B4641;
    font-weight:700;

}

/* =====================================================
   PROGRESS
===================================================== */

.stProgress > div > div{

    background:#4151E6;

}

/* =====================================================
   HR
===================================================== */

hr{

    border-color:#5B4641;

}

/* ===========================================
   OVERRIDE WARNA TOMBOL
=========================================== */

.stButton button,
.stButton button *{
    color:white !important;
}

.stDownloadButton button,
.stDownloadButton button *{
    color:white !important;
}

button[kind="primary"],
button[kind="primary"] *{
    color:white !important;
}

</style>
""", unsafe_allow_html=True)

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-title">
        IMOKEY
        </div>

        <div class="sidebar-subtitle">
        Sentiment Analysis
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================
# Navigation
# ==========================

pg = st.navigation([

    st.Page("pages/1_home.py",
            title="Home",
            icon="🏠"),

    st.Page("pages/2_upload_dataset.py",
            title="Upload Dataset",
            icon="📂"),

    st.Page("pages/3_cleaning_data.py",
            title="Cleaning Data",
            icon="🧹"),

    st.Page("pages/4_preprocessing.py",
            title="Preprocessing",
            icon="⚙️"),

    st.Page("pages/5_labeling.py",
            title="Labeling",
            icon="🏷️"),

    st.Page("pages/6_split_data.py",
            title="Split Data",
            icon="✂️"),

    st.Page("pages/7_tf-idf.py",
            title="TF-IDF",
            icon="📝"),

    st.Page("pages/8_pelatihan_model.py",
            title="Pelatihan Model",
            icon="🧠"),

    st.Page("pages/9_evaluasi.py",
            title="Evaluasi",
            icon="📊"),

    st.Page("pages/10_testing_model.py",
            title="Testing Model",
            icon="🧪"),

])

pg.run()