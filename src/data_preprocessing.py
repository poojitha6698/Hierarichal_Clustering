import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib


def load_data(path):
    return pd.read_csv(path)


def preprocess(df):

    features = df[
        [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ]

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(features)

    joblib.dump(
        scaler,
        "models/scaler.pkl"
    )

    return scaled_data