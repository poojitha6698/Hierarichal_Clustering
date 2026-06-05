import streamlit as st
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.append(str(root))

from src.utils import (
    load_dataset,
    plot_correlation,
    plot_income_vs_score,
    plot_age_distribution
)

st.title("📈 Exploratory Data Analysis")

df = load_dataset(
    "data/Mall_Customers.csv"
)

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.subheader("Dataset Shape")

st.write(df.shape)

st.subheader("Data Types")

st.write(df.dtypes)

st.subheader("Summary Statistics")

st.dataframe(df.describe())

st.subheader("Age Distribution")

st.pyplot(
    plot_age_distribution(df)
)

st.subheader(
    "Income vs Spending Score"
)

st.pyplot(
    plot_income_vs_score(df)
)

st.subheader("Correlation Heatmap")

st.pyplot(
    plot_correlation(df)
)