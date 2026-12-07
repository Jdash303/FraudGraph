
import sqlite3
import json
from datetime import datetime

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="FraudGraph API",
    description="API de detección de fraude financiero mediante Machine Learning",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("ml/random_forest.joblib")

with open("ml/threshold.json", "r") as file:
    THRESHOLD = json.load(file)["threshold"]

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def init_db():
    conn = sqlite3.connect("fraudgraph.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_index INTEGER,
            actual_class INTEGER,
            prediction TEXT,
            fraud_probability REAL,
            threshold REAL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


init_db()


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/")
def home():
    return {
        "project": "FraudGraph",
        "status": "online",
        "model": "Random Forest",
        "threshold": THRESHOLD
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }



@app.post("/predict")
def predict(transaction: Transaction):

    if set(transaction.features.keys()) != set(FEATURES):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "Debes proporcionar exactamente las 29 características requeridas.",
                "required_features": FEATURES
            }
        )

    data = pd.DataFrame(
        [[transaction.features[name] for name in FEATURES]],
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


@app.get("/predict-sample/{index}")
def predict_sample(index: int):

    df = pd.read_csv("ml/data/creditcard.csv")

    if index < 0 or index >= len(df):
        return {"error": "Índice fuera del dataset"}

    sample = df.iloc[index]

    features = sample.drop(
        labels=["Class", "Time"],
        errors="ignore"
    )

    data = pd.DataFrame(
        [features.to_dict()],
        columns=FEATURES
    )

    probability = float(model.predict_proba(data)[0][1])

    prediction = (
        "FRAUDE" if probability >= THRESHOLD else "LEGITIMA"
    )

    conn = sqlite3.connect("fraudgraph.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO transactions (
            transaction_index,
            actual_class,
            prediction,
            fraud_probability,
            threshold,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        index,
        int(sample["Class"]),
        prediction,
        probability,
        THRESHOLD,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()

    return {
        "transaction_index": index,
        "actual_class": int(sample["Class"]),
        "prediction": prediction,
        "fraud_probability": round(probability, 4),
        "threshold": THRESHOLD
    }


@app.get("/history")
def get_history():

    conn = sqlite3.connect("fraudgraph.db")
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM transactions ORDER BY id DESC"
    )

    rows = cursor.fetchall()
    conn.close()

    return {
        "total": len(rows),
        "transactions": [dict(row) for row in rows]
    }
