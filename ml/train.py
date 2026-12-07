
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("Cargando dataset...")

df = pd.read_csv("ml/data/creditcard.csv")

X = df.drop(columns=["Class", "Time"], errors="ignore")
y = df["Class"]

# Separar entrenamiento, validación y prueba
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("Entrenamiento:", len(X_train))
print("Validación:", len(X_val))
print("Prueba:", len(X_test))

# Entrenar Random Forest
print("\nEntrenando Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Optimizar umbral usando validación
val_probabilities = model.predict_proba(X_val)[:, 1]

print("\nRESULTADOS POR UMBRAL")

for threshold in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
    predictions = (val_probabilities >= threshold).astype(int)

    precision = precision_score(y_val, predictions, zero_division=0)
    recall = recall_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)

    print(
        f"Umbral: {threshold:.2f} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )

# Evaluación final con umbral 0.50
test_probabilities = model.predict_proba(X_test)[:, 1]

predictions = (test_probabilities >= 0.50).astype(int)

print("\nEVALUACIÓN FINAL")
print("PR-AUC:", average_precision_score(y_test, test_probabilities))
print("Matriz de confusión:")
print(confusion_matrix(y_test, predictions))

# Guardar modelo
joblib.dump(model, "ml/random_forest.joblib")

print("\nModelo guardado correctamente.")
