
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

print("=" * 50)
print("FRAUDGRAPH - PREPARACION DE DATOS")
print("=" * 50)

# 1. Cargar dataset original
df = pd.read_csv("ml/data/creditcard.csv")

print("\nDataset original:", df.shape)

# 2. Eliminar registros exactamente duplicados
df_clean = df.drop_duplicates().copy()

print("Dataset sin duplicados:", df_clean.shape)
print("Registros eliminados:", len(df) - len(df_clean))

# 3. Separar características y variable objetivo
X = df_clean.drop(columns=["Class"])
y = df_clean["Class"]

# 4. Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Comprobar duplicados entre entrenamiento y prueba
train_keys = pd.MultiIndex.from_frame(X_train)
test_keys = pd.MultiIndex.from_frame(X_test)

overlap = train_keys.isin(test_keys).sum()

# 6. Guardar los conjuntos
output = Path("ml/data")
output.mkdir(parents=True, exist_ok=True)

X_train.assign(Class=y_train).to_csv(
    output / "train.csv", index=False
)

X_test.assign(Class=y_test).to_csv(
    output / "test.csv", index=False
)

# 7. Mostrar resultados
print("\nDISTRIBUCION DE DATOS")

print("Entrenamiento:", len(X_train))
print("Prueba:", len(X_test))

print("\nFraudes en entrenamiento:", int(y_train.sum()))
print("Fraudes en prueba:", int(y_test.sum()))

print("\nDuplicados entre entrenamiento y prueba:", overlap)

print("\nPreparacion completada.")
