
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split

# Cargar dataset
df = pd.read_csv("ml/data/creditcard.csv")

X = df.drop(columns=["Class", "Time"], errors="ignore")
y = df["Class"]

# Separar datos de prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

# Cargar modelo entrenado
model = joblib.load("ml/random_forest.joblib")

# Predicciones
probabilities = model.predict_proba(X_test)[:, 1]

threshold = 0.20
predictions = (probabilities >= threshold).astype(int)

print("\n===== FRAUDGRAPH EVALUATION =====")

print("\nPR-AUC:")
print(average_precision_score(y_test, probabilities))

print("\nPRECISION:")
print(precision_score(y_test, predictions))

print("\nRECALL:")
print(recall_score(y_test, predictions))

print("\nF1 SCORE:")
print(f1_score(y_test, predictions))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))
