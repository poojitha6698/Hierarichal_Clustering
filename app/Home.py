import streamlit as st

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="wide"
)

st.title(
    "🛍 Customer Segmentation using Hierarchical Clustering"
)

st.markdown("""
### Project Overview

This project groups customers based on:

- Age
- Annual Income
- Spending Score

### Workflow

1. Data Analysis
2. Hierarchical Clustering
3. Dendrogram Analysis
4. Cluster Prediction

Use the left sidebar to navigate.
""")

