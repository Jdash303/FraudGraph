
import pandas as pd
import requests

# Cargar dataset original
df = pd.read_csv("ml/data/creditcard.csv")

# Buscar una transacción fraudulenta
fraud = df[df["Class"] == 1].iloc[0]

# Preparar las 29 características
features = fraud.drop(labels=["Class", "Time"], errors="ignore").to_dict()

# Enviar transacción a nuestra API
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": features}
)

print("\nRESULTADO DE FRAUDGRAPH")
print("Estado HTTP:", response.status_code)
print("Resultado real:", "FRAUDE")
print("Respuesta de la API:", response.json())
