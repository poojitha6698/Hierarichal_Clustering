import pandas as pd
import joblib

from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import KNeighborsClassifier

from data_preprocessing import (
    load_data,
    preprocess
)

df = load_data(
    "data/Mall_Customers.csv"
)

X = preprocess(df)

cluster_model = AgglomerativeClustering(
    n_clusters=5
)

labels = cluster_model.fit_predict(X)

knn = KNeighborsClassifier(
    n_neighbors=5
)

knn.fit(
    X,
    labels
)

joblib.dump(
    knn,
    "models/hierarchical_model.pkl"
)

print("Model Saved")