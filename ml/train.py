
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("Cargando dataset...")

df = pd.read_csv("ml/data/creditcard.csv")

# Eliminar registros duplicados exactos
original_size = len(df)
df = df.drop_duplicates().reset_index(drop=True)

print("Filas originales:", original_size)
print("Duplicados eliminados:", original_size - len(df))
print("Filas finales:", len(df))

X = df.drop(columns=["Class", "Time"], errors="ignore")
y = df["Class"]

# División 70 % entrenamiento, 15 % validación, 15 % prueba
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("\nTAMAÑOS")
print("Entrenamiento:", len(X_train))
print("Validación:", len(X_val))
print("Prueba:", len(X_test))

# Entrenar modelo
print("\nEntrenando Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Seleccionar umbral usando exclusivamente validación
val_probabilities = model.predict_proba(X_val)[:, 1]

best_threshold = 0.20
best_f1 = 0

for threshold in [i / 100 for i in range(5, 96)]:
    predictions = (val_probabilities >= threshold).astype(int)
    score = f1_score(y_val, predictions, zero_division=0)

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("\nSELECCIÓN DEL UMBRAL")
print("Umbral seleccionado:", round(best_threshold, 2))
print("F1 en validación:", round(best_f1, 4))

# Evaluación final: prueba independiente
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= best_threshold).astype(int)

print("\nRESULTADOS FINALES EN PRUEBA")
print("PR-AUC:", round(average_precision_score(y_test, test_probabilities), 4))
print("Precision:", round(precision_score(y_test, test_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, test_predictions, zero_division=0), 4))
print("F1:", round(f1_score(y_test, test_predictions, zero_division=0), 4))

print("\nMATRIZ DE CONFUSIÓN")
print(confusion_matrix(y_test, test_predictions))

print("\nREPORTE DE CLASIFICACIÓN")
print(classification_report(y_test, test_predictions, zero_division=0))

# Guardar modelo y umbral
joblib.dump(model, "ml/random_forest.joblib")

with open("ml/threshold.json", "w") as file:
    json.dump({"threshold": best_threshold}, file, indent=4)

print("\nModelo guardado: ml/random_forest.joblib")
print("Umbral guardado: ml/threshold.json")
