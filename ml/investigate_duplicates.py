
import pandas as pd

df = pd.read_csv("ml/data/creditcard.csv")

print("=" * 50)
print("FRAUDGRAPH - INVESTIGACION DE DUPLICADOS")
print("=" * 50)

# Registros duplicados, contando todas las apariciones
all_duplicates = df[df.duplicated(keep=False)]

print("\n1. REGISTROS PERTENECIENTES A GRUPOS DUPLICADOS")
print("Total:", len(all_duplicates))

print("\nDistribucion por clase:")
print(all_duplicates["Class"].value_counts())

# Apariciones duplicadas después de la primera
repeated = df[df.duplicated(keep="first")]

print("\n2. REPETICIONES ADICIONALES")
print("Total:", len(repeated))

print("\nDistribucion por clase:")
print(repeated["Class"].value_counts())

# Duplicados considerando solo las características,
# sin incluir la etiqueta Class
features = df.drop(columns=["Class"])

feature_duplicates = df[
    df.duplicated(subset=features.columns, keep=False)
]

print("\n3. DUPLICADOS EN LAS CARACTERISTICAS")
print("Total:", len(feature_duplicates))

print("\nDistribucion por clase:")
print(feature_duplicates["Class"].value_counts())

# Comprobar si existen características idénticas
# asociadas a etiquetas diferentes
label_counts = (
    feature_duplicates
    .groupby(list(features.columns), dropna=False)["Class"]
    .nunique()
)

conflicts = label_counts[label_counts > 1]

print("\n4. CONFLICTOS DE ETIQUETAS")
print("Grupos con características idénticas y etiquetas diferentes:",
      len(conflicts))

print("\nInvestigacion completada.")
