import streamlit as st
import pandas as pd
import numpy as np
import joblib

import plotly.express as px
import plotly.graph_objects as go

# ===============================
# PAGE CONFIG
# ===============================

st.set_page_config(
    page_title="credit card  Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

# ===============================
# LOAD DATA
# ===============================

@st.cache_data
def load_data():
    return pd.read_csv("creditcard.csv")

df = load_data()

model = joblib.load("fraud_model.pkl")

# ===============================
# SIDEBAR
# ===============================

st.sidebar.title("🛡️ Credit Card Fraud Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analytics",
        "Prediction"
    ]
)

# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("🛡️ Credit Card Fraud Detection Dashboard")

    total_transactions = len(df)
    fraud_count = int(df["Class"].sum())
    legit_count = total_transactions - fraud_count
    fraud_rate = fraud_count / total_transactions * 100
    total_amount = df["Amount"].sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Transactions",
        f"{total_transactions:,}"
    )

    c2.metric(
        "Fraud Cases",
        f"{fraud_count:,}"
    )

    c3.metric(
        "Fraud Rate",
        f"{fraud_rate:.3f}%"
    )

    c4.metric(
        "Volume",
        f"${total_amount:,.0f}"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=fraud_rate,
                title={"text": "System Fraud Risk"},
                gauge={
                    "axis": {"range": [0, 100]}
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        pie = px.pie(
            df,
            names="Class",
            hole=0.65,
            title="Fraud vs Legitimate Transactions"
        )

        st.plotly_chart(
            pie,
            use_container_width=True
        )

    st.markdown("---")

    df["Hour"] = (df["Time"] // 3600) % 24

    hourly = (
        df[df["Class"] == 1]
        .groupby("Hour")
        .size()
        .reset_index(name="Fraud Count")
    )

    fig = px.line(
        hourly,
        x="Hour",
        y="Fraud Count",
        markers=True,
        title="Fraud Activity By Hour"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==================================================
# ANALYTICS
# ==================================================

elif page == "Analytics":

    st.title("📊 Credit Card Fraud Analytics Center")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="Amount",
            color="Class",
            nbins=100,
            title="Transaction Amount Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.box(
            df,
            x="Class",
            y="Amount",
            title="Fraud vs Legit Amounts"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("Feature Importance")

    try:

        importance = pd.DataFrame({
            "Feature": df.drop(
                "Class",
                axis=1
            ).columns,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            "Importance",
            ascending=False
        ).head(15)

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top Fraud Indicators"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    except:
        st.warning(
            "Feature importance unavailable."
        )

    st.markdown("---")

    st.subheader("Correlation Heatmap")

    corr = df.sample(
        min(5000, len(df))
    ).corr()

    fig = px.imshow(
        corr,
        aspect="auto",
        title="Feature Correlation Matrix"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==================================================
# PREDICTION
# ==================================================

else:

    st.title("🤖 AI Credit Card Fraud Prediction Center")

    st.info(
        "Analyze random transactions from dataset"
    )

    sample = (
        df.drop(
            "Class",
            axis=1
        )
        .sample(1)
    )

    st.subheader("Transaction Details")

    st.dataframe(
        sample,
        use_container_width=True
    )

    if st.button("Analyze Transaction"):

        prediction = model.predict(sample)[0]

        probability = model.predict_proba(
            sample
        )[0][1]

        c1, c2 = st.columns(2)

        with c1:

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    title={
                        "text":
                        "Fraud Probability"
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100]
                        }
                    }
                )
            )

            st.plotly_chart(
                gauge,
                use_container_width=True
            )

        with c2:

            prob_chart = px.bar(
                x=[
                    "Legitimate",
                    "Fraud"
                ],
                y=[
                    1 - probability,
                    probability
                ],
                title="Prediction Confidence"
            )

            st.plotly_chart(
                prob_chart,
                use_container_width=True
            )

        st.markdown("---")

        if prediction == 1:

            st.error(
                f"🚨 FRAUD DETECTED ({probability:.2%})"
            )

        else:

            st.success(
                f"✅ LEGITIMATE ({1-probability:.2%})"
            )

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "Credit Card Fraud Detection & Risk Analytics Platform"
)