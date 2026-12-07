
import pandas as pd
import numpy as np

# Cargar dataset
df = pd.read_csv("ml/data/creditcard.csv")

# Información general
print("\n--- DIMENSIONES DEL DATASET ---")
print(df.shape)

print("\n--- PRIMERAS 5 TRANSACCIONES ---")
print(df.head())

print("\n--- INFORMACIÓN DE COLUMNAS ---")
print(df.info())

print("\n--- VALORES FALTANTES ---")
print(df.isnull().sum().sum())

print("\n--- DISTRIBUCIÓN DE CLASES ---")
print(df["Class"].value_counts())

print("\n--- PORCENTAJE DE FRAUDES ---")
print(df["Class"].value_counts(normalize=True) * 100)

print("\n--- ESTADÍSTICAS DESCRIPTIVAS ---")
print(df.describe())


import matplotlib.pyplot as plt

# Distribución de clases
class_counts = df["Class"].value_counts()

plt.figure(figsize=(8, 5))
class_counts.plot(kind="bar")
plt.title("Distribución de transacciones")
plt.xlabel("Clase (0 = legítima, 1 = fraude)")
plt.ylabel("Cantidad")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("ml/class_distribution.png")
plt.show()

# Distribución de montos
plt.figure(figsize=(8, 5))
df["Amount"].hist(bins=50)
plt.title("Distribución de montos de transacciones")
plt.xlabel("Monto")
plt.ylabel("Frecuencia")
plt.tight_layout()
plt.savefig("ml/amount_distribution.png")
plt.show()
