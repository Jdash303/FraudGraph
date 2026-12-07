
import pandas as pd
from pathlib import Path

# 1. Cargar datos
file_path = Path("ml/data/creditcard.csv")
df = pd.read_csv(file_path)

print("=" * 50)
print("FRAUDGRAPH - ANALISIS EXPLORATORIO")
print("=" * 50)

# 2. Dimensiones
print("\n1. DIMENSIONES")
print("Filas:", df.shape[0])
print("Columnas:", df.shape[1])

# 3. Columnas
print("\n2. COLUMNAS")
print(df.columns.tolist())

# 4. Valores faltantes
print("\n3. VALORES FALTANTES")
print(df.isnull().sum().sum())
print(df.isnull().sum()[df.isnull().sum() > 0])

# 5. Registros duplicados
print("\n4. REGISTROS DUPLICADOS")
print(df.duplicated().sum())

# 6. Distribución de clases
print("\n5. DISTRIBUCION DE TRANSACCIONES")
print(df["Class"].value_counts())

fraud_count = (df["Class"] == 1).sum()
normal_count = (df["Class"] == 0).sum()

print(f"\nTransacciones fraudulentas: {fraud_count}")
print(f"Transacciones legítimas: {normal_count}")
print(f"Porcentaje de fraude: {fraud_count / len(df) * 100:.4f}%")

# 7. Estadísticas del importe
print("\n6. ESTADISTICAS DEL IMPORTE")
print(df.groupby("Class")["Amount"].describe())

# 8. Estadísticas de las transacciones
print("\n7. ESTADISTICAS GENERALES")
print(df.describe().round(2))

print("\nAnalisis exploratorio completado.")
