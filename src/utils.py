import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import dendrogram


def load_dataset(path):
    return pd.read_csv(path)


def plot_missing_values(df):

    missing = df.isnull().sum()

    fig, ax = plt.subplots(figsize=(8,4))

    missing.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Missing Values")

    return fig


def plot_correlation(df):

    numeric_df = df.select_dtypes(include=["number"])

    fig, ax = plt.subplots(figsize=(8,6))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    ax.set_title("Correlation Matrix")

    return fig


def plot_income_vs_score(df):

    fig, ax = plt.subplots(figsize=(8,6))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        ax=ax
    )

    ax.set_title(
        "Income vs Spending Score"
    )

    return fig


def plot_age_distribution(df):

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(
        df["Age"],
        bins=20,
        kde=True,
        ax=ax
    )

    ax.set_title("Age Distribution")

    return fig


def plot_dendrogram(linkage_matrix):

    fig, ax = plt.subplots(figsize=(12,6))

    dendrogram(
        linkage_matrix,
        ax=ax
    )

    ax.set_title(
        "Hierarchical Clustering Dendrogram"
    )

    ax.set_xlabel("Customers")

    ax.set_ylabel("Distance")

    return fig