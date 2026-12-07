
from sklearn.datasets import fetch_openml
from pathlib import Path
import pandas as pd

print("Descargando dataset...")

dataset = fetch_openml(data_id=1597, as_frame=True)

df = dataset.frame.copy()

if "Class" not in df.columns:
    df["Class"] = dataset.target

df["Class"] = pd.to_numeric(df["Class"])

output = Path("ml/data/creditcard.csv")
output.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output, index=False)

print("\nDescarga completada.")
print("Filas:", len(df))
print("Columnas:", len(df.columns))
print("Fraudes:", int((df["Class"] == 1).sum()))
print("Archivo:", output)
