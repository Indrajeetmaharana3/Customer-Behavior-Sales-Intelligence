import pandas as pd
import numpy as np
import joblib
import os

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load trained model
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "customer_spending_model.pkl"
)

reg_model = joblib.load(MODEL_PATH)


def predict_customer_spending(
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

    # Predict log-transformed spending
    predicted_log = reg_model.predict(customer)[0]

    # Convert prediction back to original scale
    predicted_spending = np.expm1(predicted_log)

    return round(float(predicted_spending), 2)