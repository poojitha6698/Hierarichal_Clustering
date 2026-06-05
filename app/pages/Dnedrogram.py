import streamlit as st
import pandas as pd

from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.append(str(root))

from scipy.cluster.hierarchy import linkage
from sklearn.preprocessing import StandardScaler

from src.utils import (
    load_dataset,
    plot_dendrogram
)

st.title(
    "🌳 Hierarchical Clustering Dendrogram"
)

df = load_dataset(
    "data/Mall_Customers.csv"
)

features = df[
    [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

scaler = StandardScaler()

scaled = scaler.fit_transform(
    features
)

linkage_matrix = linkage(
    scaled,
    method="ward"
)

st.markdown("""
### Dendrogram

The dendrogram helps determine
the optimal number of clusters.

Long vertical lines indicate
good separation between clusters.
""")

fig = plot_dendrogram(
    linkage_matrix
)

st.pyplot(fig)