import streamlit as st

# ======================================================
# untuk tabel distribusi labeling
# ======================================================

def tampilkan_distribusi_label(jumlah):

    positive = int(jumlah.get("Positive", 0))
    negative = int(jumlah.get("Negative", 0))

    total = positive + negative

    if total == 0:
        st.warning("Belum ada data label.")
        return

    persen_positive = positive / total * 100
    persen_negative = negative / total * 100

    html = f"""
    <div style="
        border: 2px solid #5B4641;
        border-radius: 10px;
        padding: 20px;
        background: #FFFFFF;
        color: #5B4641;
        margin-top: 10px;
    ">

        <div style="
            display: flex;
            justify-content: space-between;
            margin-bottom: 20px;
            font-size: 16px;
        ">
            <strong>📊 Distribusi Label</strong>
            <span>Total Data: <b>{total}</b></span>
        </div>

        <div style="margin-bottom: 18px;">
            <div style="
                display: flex;
                justify-content: space-between;
                margin-bottom: 6px;
                font-weight: 600;
            ">
                <span>Positive</span>
                <span>{positive} ({persen_positive:.2f}%)</span>
            </div>

            <div style="
                height: 32px;
                background: #E8F4F2;
                border-radius: 8px;
                overflow: hidden;
            ">
                <div style="
                    width: {persen_positive}%;
                    height: 100%;
                    background: #4151E6;
                    border-radius: 8px;
                "></div>
            </div>
        </div>

        <div>
            <div style="
                display: flex;
                justify-content: space-between;
                margin-bottom: 6px;
                font-weight: 600;
            ">
                <span>Negative</span>
                <span>{negative} ({persen_negative:.2f}%)</span>
            </div>

            <div style="
                height: 32px;
                background: #E8F4F2;
                border-radius: 8px;
                overflow: hidden;
            ">
                <div style="
                    width: {persen_negative}%;
                    height: 100%;
                    background: #4151E6;
                    border-radius: 8px;
                "></div>
            </div>
        </div>

    </div>
    """

    st.html(html)

def tampilkan_distribusi_split(distribusi, key=None):

    total_training = int(distribusi["Training"].sum())
    total_testing = int(distribusi["Testing"].sum())

    total = total_training + total_testing

    if total == 0:
        st.warning("Data distribusi belum tersedia.")
        return

    training_pct = total_training / total * 100
    testing_pct = total_testing / total * 100

    # ==========================================
    # Detail jumlah Positive & Negative
    # ==========================================

    positive_training = int(
        distribusi.loc["Positive", "Training"]
    )

    positive_testing = int(
        distribusi.loc["Positive", "Testing"]
    )

    negative_training = int(
        distribusi.loc["Negative", "Training"]
    )

    negative_testing = int(
        distribusi.loc["Negative", "Testing"]
    )

    html = f"""
    <div style="
        border: 2px solid #5B4641;
        border-radius: 12px;
        padding: 22px;
        background-color: #FFFFFF;
        margin: 10px 0 20px 0;
        color: #5B4641;
    ">

        <!-- ================= HEADER ================= -->

        <div style="
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 22px;
            color: #5B4641;
        ">

            <span style="
                font-size: 14px;
                color: #5B4641;
            ">
                Total Data: <b>{total:,}</b>
            </span>

        </div>


        <!-- ================= TRAINING ================= -->

        <div style="
            margin-bottom: 20px;
        ">

            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 7px;
                color: #5B4641;
                font-weight: 600;
                font-size: 14px;
            ">

                <span>Training</span>

                <span>
                    {total_training:,} ({training_pct:.2f}%)
                </span>

            </div>


            <!-- Training Bar -->

            <div style="
                width: 100%;
                height: 32px;
                background: #E8F4F2;
                border-radius: 8px;
                overflow: hidden;
            ">

                <div style="
                    width: {training_pct:.2f}%;
                    height: 100%;
                    background: #4151E6;
                    border-radius: 8px;
                "></div>

            </div>


            <!-- Detail Training -->

            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-top: 7px;
                padding: 0 2px;
                color: #5B4641;
                font-size: 14px;
                font-weight: 500;
            ">

                <span>
                    Positive: <b>{positive_training:,}</b>
                </span>

                <span>
                    Negative: <b>{negative_training:,}</b>
                </span>

            </div>

        </div>


        <!-- ================= TESTING ================= -->

        <div>

            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 7px;
                color: #5B4641;
                font-weight: 600;
                font-size: 14px;
            ">

                <span>Testing</span>

                <span>
                    {total_testing:,} ({testing_pct:.2f}%)
                </span>

            </div>


            <!-- Testing Bar -->

            <div style="
                width: 100%;
                height: 32px;
                background: #E8F4F2;
                border-radius: 8px;
                overflow: hidden;
            ">

                <div style="
                    width: {testing_pct:.2f}%;
                    height: 100%;
                    background: #4151E6;
                    border-radius: 8px;
                "></div>

            </div>


            <!-- Detail Testing -->

            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-top: 7px;
                padding: 0 2px;
                color: #5B4641;
                font-size: 14px;
                font-weight: 500;
            ">

                <span>
                    Positive: <b>{positive_testing:,}</b>
                </span>

                <span>
                    Negative: <b>{negative_testing:,}</b>
                </span>

            </div>

        </div>

    </div>
    """

    st.html(html)