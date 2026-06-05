import streamlit as st

from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.append(str(root))

from src.predictor import predict_cluster

st.title(
    "🎯 Customer Cluster Predictor"
)

col1, col2, col3 = st.columns(3)

with col1:

    age = st.slider(
        "Age",
        18,
        80,
        30
    )

with col2:

    income = st.slider(
        "Annual Income",
        10,
        150,
        50
    )

with col3:

    score = st.slider(
        "Spending Score",
        1,
        100,
        50
    )

if st.button(
    "Predict Cluster",
    use_container_width=True
):

    cluster = predict_cluster(
        age,
        income,
        score
    )

    cluster_names = {

        0: "Premium Customers",

        1: "High Spenders",

        2: "Average Customers",

        3: "Budget Customers",

        4: "Young Shoppers"

    }

    st.success(
        f"Cluster : {cluster}"
    )

    st.info(
        cluster_names[cluster]
    )