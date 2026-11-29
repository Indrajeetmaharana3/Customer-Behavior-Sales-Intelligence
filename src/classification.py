import pandas as pd
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "repeat_purchase_model.pkl"
)

rf_model = joblib.load(MODEL_PATH)


def predict_repeat_purchase(
    recency,
    frequency,
    monetary,
    total_quantity,
    average_order_value
):
    customer = pd.DataFrame([{
        "Recency": recency,
        "Frequency": frequency,
        "Monetary": monetary,
        "TotalQuantity": total_quantity,
        "AverageOrderValue": average_order_value
    }])

    prediction = rf_model.predict(customer)[0]
    probability = rf_model.predict_proba(customer)[0][1]

    result = (
        "Likely to Purchase Again"
        if prediction == 1
        else "Unlikely to Purchase Again"
    )

    return result, round(probability * 100, 2)
