import pandas as pd
import numpy as np
import joblib
import os

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load model and scaler
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "customer_segmentation_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "models", "clustering_scaler.pkl"
)

kmeans_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def predict_customer_segment(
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

    # Apply log transformation
    customer_log = np.log1p(customer)

    # Scale features
    customer_scaled = scaler.transform(customer_log)

    # Predict cluster
    cluster = kmeans_model.predict(customer_scaled)[0]

    segment_names = {
        0: "Recent Customers",
        1: "Inactive / Low-Value Customers",
        2: "Occasional Customers",
        3: "VIP / High-Value Customers"
    }

    return segment_names[cluster]