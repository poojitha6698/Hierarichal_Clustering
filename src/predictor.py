import joblib
import numpy as np

scaler = joblib.load(
    "models/scaler.pkl"
)

model = joblib.load(
    "models/hierarchical_model.pkl"
)


def predict_cluster(
        age,
        income,
        spending_score
):

    data = np.array(
        [[
            age,
            income,
            spending_score
        ]]
    )

    scaled = scaler.transform(data)

    prediction = model.predict(
        scaled
    )

    return int(prediction[0])