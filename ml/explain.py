
from functools import lru_cache

import numpy as np
import pandas as pd
import shap

from ml.predictor import model, FEATURES


@lru_cache(maxsize=1)
def get_explainer():
    return shap.TreeExplainer(model)


def explain_features(features):
    data = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )

    explainer = get_explainer()
    shap_values = explainer.shap_values(data)

    # Compatibilidad con distintas versiones de SHAP
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[1])[0]
    else:
        values = np.asarray(shap_values)

        if values.ndim == 3:
            values = values[0, :, 1]
        else:
            values = values[0]

    expected = np.asarray(explainer.expected_value)

    if expected.ndim > 0:
        base_value = float(expected[1])
    else:
        base_value = float(expected)

    contributions = []

    for feature, value in zip(FEATURES, values):
        contributions.append({
            "feature": feature,
            "contribution": round(float(value), 6),
            "impact": "Aumenta el riesgo" if value > 0
                      else "Reduce el riesgo"
        })

    contributions.sort(
        key=lambda item: abs(item["contribution"]),
        reverse=True
    )

    return {
        "base_value": round(base_value, 6),
        "top_features": contributions[:8]
    }
