

\# FraudGraph

\### AI-Powered Financial Fraud Detection System



FraudGraph is a machine learning project designed to detect potentially fraudulent financial transactions using a Random Forest classification model.



\## Project Overview



The system analyzes transaction data, estimates fraud probability, classifies transactions and stores prediction results in a database.



\## Technologies



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Random Forest

\- FastAPI

\- SQLite

\- JavaScript

\- HTML5

\- CSS3

\- Chart.js



\## Architecture



```text

Dataset

&#x20;  |

&#x20;  v

Data Processing

&#x20;  |

&#x20;  v

Random Forest Model

&#x20;  |

&#x20;  v

FastAPI

&#x20;  |

&#x20;  v

Dashboard

&#x20;  |

&#x20;  v

SQLite Database

```



\## Machine Learning



The model was trained using the Credit Card Fraud Detection dataset.



Dataset characteristics:



\- 284,807 transactions

\- 492 fraudulent transactions

\- 284,315 legitimate transactions

\- 29 input features

\- Highly imbalanced classification problem



\## Model Evaluation



Validation threshold: 0.20



Additional evaluation on a separate partition:



| Metric | Result |

|---|---:|

| PR-AUC | 0.8280 |

| Precision | 0.7326 |

| Recall | 0.8514 |

| F1-score | 0.7875 |



Confusion matrix:



| | Predicted Legitimate | Predicted Fraud |

|---|---:|---:|

| Actual Legitimate | 42,625 | 23 |

| Actual Fraud | 11 | 63 |



Note: These additional evaluation results use a new split that may overlap with the model's training data. They are not an independent final test.



\## Features



\- Fraud probability estimation

\- Transaction classification

\- REST API with FastAPI

\- Interactive monitoring dashboard

\- Persistent transaction history with SQLite

\- Fraud detection statistics



\## Installation



Clone the repository:



```bash

git clone YOUR\_REPOSITORY\_URL

cd wow

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Start the API:



```bash

uvicorn main:app --reload

```



Start the dashboard:



```bash

python -m http.server 5500 --directory dashboard

```



Open:



http://127.0.0.1:5500



API documentation:



http://127.0.0.1:8000/docs



\## Project Structure



```text

wow/

│

├── dashboard/

│   ├── index.html

│   ├── style.css

│   └── script.js

│

├── ml/

│   ├── data/

│   ├── train.py

│   ├── evaluate.py

│   └── random\_forest.joblib

│

├── main.py

├── fraudgraph.db

└── README.md

```



\## Future Improvements



\- Real-time transaction processing

\- Advanced fraud pattern analysis

\- Model explainability with SHAP

\- Automated model monitoring

\- Cloud deployment



\## Disclaimer



This project is an educational machine learning prototype. It is not intended for production financial decisions.



