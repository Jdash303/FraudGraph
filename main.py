from ml.explain import explain_features
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ml.predictor import (
    model,
    FEATURES,
    THRESHOLD,
    predict_transaction
)

from database.db import (
    init_db,
    save_transaction,
    get_history
)

app = FastAPI(
    title="FraudGraph API",
    description="Sistema de detección de fraude financiero mediante Machine Learning",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

@app.get("/explain-sample/{index}")
def explain_sample(index: int):

    df = pd.read_csv("ml/data/creditcard.csv")

    if index < 0 or index >= len(df):
        raise HTTPException(
            status_code=404,
            detail="Índice fuera del dataset"
        )

    sample = df.iloc[index]

    features = sample.drop(
        labels=["Class", "Time"],
        errors="ignore"
    ).to_dict()

    return {
        "transaction_index": index,
        "actual_class": int(sample["Class"]),
        **explain_features(features)
    }

@app.post("/explain")
def explain_transaction(transaction: Transaction):

    if set(transaction.features.keys()) != set(FEATURES):
        raise HTTPException(
            status_code=422,
            detail="Debes proporcionar exactamente las 29 características."
        )

    return explain_features(transaction.features)


@app.get("/predict-sample/{index}")
def predict_sample(index: int):

    df = pd.read_csv("ml/data/creditcard.csv")

    if index < 0 or index >= len(df):
        raise HTTPException(
            status_code=404,
            detail="Índice fuera del dataset"
        )

    sample = df.iloc[index]

    features = sample.drop(
        labels=["Class", "Time"],
        errors="ignore"
    ).to_dict()

    result = predict_transaction(features)

    save_transaction(index, int(sample["Class"]), result)

    return {
        "transaction_index": index,
        "actual_class": int(sample["Class"]),
        **result
    }


@app.get("/history")
def history():
    transactions = get_history()

    return {
        "total": len(transactions),
        "transactions": transactions
    }
