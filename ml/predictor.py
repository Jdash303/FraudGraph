
import json
import joblib
import pandas as pd

model = joblib.load("ml/random_forest.joblib")

with open("ml/threshold.json", "r") as file:
    THRESHOLD = json.load(file)["threshold"]

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def predict_transaction(features):
    data = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )

    probability = float(model.predict_proba(data)[0][1])

    prediction = (
        "FRAUDE" if probability >= THRESHOLD else "LEGITIMA"
    )

    return {
        "prediction": prediction,
        "fraud_probability": round(probability, 4),
        "threshold": THRESHOLD
    }
