# FraudGraph

### AI-Powered Financial Fraud Detection System

FraudGraph is a machine learning project designed to detect potentially fraudulent financial transactions using a Random Forest classification model.

It combines a machine learning pipeline, REST API, interactive dashboard and persistent transaction history.

## Project Overview

FraudGraph analyzes financial transaction features, estimates the probability of fraud and classifies transactions as legitimate or fraudulent.

The system provides:
- Fraud probability estimation.
- Transaction classification.
- REST API built with FastAPI.
- Interactive monitoring dashboard.
- Transaction history stored in SQLite.
- Docker containerization and persistent storage.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- FastAPI
- SQLite
- Docker
- JavaScript
- HTML5
- CSS3
- Chart.js

## Architecture

```text
Credit Card Dataset
        |
        v
Data Processing
        |
        v
Random Forest Model
        |
        v
FastAPI REST API
        |
        +----------> Interactive Dashboard
        |
        v
SQLite Database
        |
        v
Transaction History
```

## Machine Learning

The model was trained using the Credit Card Fraud Detection dataset.

### Dataset characteristics

| Characteristic | Value |
|---|---:|
| Original transactions | 284,807 |
| Fraudulent transactions | 492 |
| Legitimate transactions | 284,315 |
| Input features | 29 |
| Duplicate rows removed | 9,144 |
| Rows after cleaning | 275,663 |

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.17% of the original data.

### Model configuration

- Algorithm: Random Forest Classifier
- Estimators: 200 trees
- Class weighting: Balanced
- Random state: 42
- Threshold selection: Maximum F1-score on the validation set
- Final threshold: 0.24

### Data splitting

The cleaned dataset was divided into three independent partitions:

| Partition | Transactions |
|---|---:|
| Training | 192,964 |
| Validation | 41,349 |
| Testing | 41,350 |

The validation set was used to select the classification threshold. Final performance was measured on the separate test set.

### Independent Test Results

| Metric | Result |
|---|---:|
| PR-AUC | 0.8152 |
| Precision | 0.8485 |
| Recall | 0.7887 |
| F1-score | 0.8175 |
| Classification threshold | 0.24 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 41,269 | 10 |
| Actual Fraud | 15 | 56 |

These results come from an independent test partition not used for model training or threshold selection.

## Features

- Fraud probability estimation.
- Automated transaction classification.
- REST API for predictions.
- Interactive dashboard with transaction statistics.
- Transaction history and SQLite persistence.
- Docker-based API deployment.
- Persistent database storage through Docker volumes.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Jdash303/FraudGraph.git
cd FraudGraph
```

### 2. Install dependencies

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Place the Credit Card Fraud Detection dataset at:

```text
ml/data/creditcard.csv
```

### 4. Start the API

```bash
uvicorn main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 5. Start the dashboard

Open another terminal and run:

```bash
python -m http.server 5500 --directory dashboard
```

Open:

http://127.0.0.1:5500

## Docker Deployment

Build the Docker image:

```bash
docker build -t fraudgraph:1.1 .
```

Create a persistent volume:

```bash
docker volume create fraudgraph-data
```

Run the container:

```powershell
docker run -d --name fraudgraph-api -p 8000:8000 -v "C:\Users\josec\Desktop\wow\ml\data:/app/ml/data:ro" -v fraudgraph-data:/data -e FRAUDGRAPH_DB_PATH=/data/fraudgraph.db fraudgraph:1.1
```

The dataset is mounted as read-only, while the SQLite database is stored in a persistent Docker volume.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict` | Analyze a transaction |
| GET | `/predict-sample/{index}` | Analyze a dataset transaction |
| GET | `/history` | Retrieve transaction history |

Interactive API documentation:

http://127.0.0.1:8000/docs

## Project Structure

```text
FraudGraph/
│
├── dashboard/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── database/
│   ├── __init__.py
│   └── db.py
│
├── ml/
│   ├── data/
│   ├── train.py
│   ├── predictor.py
│   ├── random_forest.joblib
│   └── threshold.json
│
├── tests/
│   └── test_api.py
│
├── main.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Future Improvements

- Real-time transaction processing.
- Advanced fraud pattern analysis.
- Model explainability using SHAP.
- Automated model monitoring.
- Cloud deployment.
- More advanced fraud detection models.

## Disclaimer

FraudGraph is an educational machine learning prototype. It is not intended for production financial decisions or as a replacement for professional fraud investigation systems.