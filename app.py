
import streamlit as st
from src.classification import predict_repeat_purchase
from src.regression import predict_customer_spending
from src.clustering import predict_customer_segment

st.set_page_config(
    page_title="Customer Behavior & Sales Intelligence",
    page_icon="📊",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Repeat Purchase Prediction",
        "Future Spending Prediction",
        "Customer Segmentation"
    ]
)

# Dashboard

if page == "Dashboard":

    st.title("📊 Customer Behavior & Sales Intelligence")

    st.markdown("""
    ### AI-Powered Customer Analytics Platform

    Understand customer purchasing patterns and make
    data-driven business decisions using Machine Learning.
    """)

    st.divider()

    # Project metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", "4,338")
    col2.metric("ML Models", "3")
    col3.metric("Customer Segments", "4")
    col4.metric("Dataset", "Online Retail")

    st.divider()

    st.subheader("Machine Learning Modules")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🔮 Classification")
        st.write("Predict whether customers will purchase again.")
        st.info("Algorithm: Random Forest Classifier")

    with col2:
        st.subheader("💰 Regression")
        st.write("Estimate future customer spending.")
        st.info("Algorithm: Random Forest Regressor")
    with col3:
        st.subheader("👥 Clustering")
        st.write("Group customers by purchasing behavior.")
        st.info("Algorithm: K-Means Clustering")

    st.divider()

    st.subheader("Technology Stack")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "Matplotlib | Seaborn | Streamlit"
    )


elif page == "Repeat Purchase Prediction":

    st.title("🔮 Repeat Purchase Prediction")

    st.write(
        "Predict whether a customer is likely to purchase again."
    )

    st.subheader("Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        recency = st.number_input(
            "Recency (Days)", min_value=0, value=10
        )

        frequency = st.number_input(
            "Frequency", min_value=1, value=6
        )

        monetary = st.number_input(
            "Monetary (£)", min_value=0.0, value=4085.18
        )

    with col2:
        total_quantity = st.number_input(
            "Total Quantity", min_value=1, value=2266
        )

        average_order_value = st.number_input(
            "Average Order Value (£)",
            min_value=0.0,
            value=680.86
        )

    if st.button("Predict Repeat Purchase"):

        result, probability = predict_repeat_purchase(
            recency,
            frequency,
            monetary,
            total_quantity,
            average_order_value
        )

        st.subheader("Prediction Result")

        st.success(result)

        st.metric(
            "Repeat Purchase Probability",
            f"{probability}%"
        )


elif page == "Future Spending Prediction":

    st.title("💰 Future Spending Prediction")

    st.write(
        "Predict how much a customer may spend "
        "during the future prediction period."
    )

    st.subheader("Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        recency = st.number_input(
            "Recency (Days)", min_value=0, value=10,
            key="reg_recency"
        )

        frequency = st.number_input(
            "Frequency", min_value=1, value=6,
            key="reg_frequency"
        )

        monetary = st.number_input(
            "Monetary (£)", min_value=0.0, value=4085.18,
            key="reg_monetary"
        )

    with col2:
        total_quantity = st.number_input(
            "Total Quantity", min_value=1, value=2266,
            key="reg_quantity"
        )

        average_order_value = st.number_input(
            "Average Order Value (£)",
            min_value=0.0, value=680.86,
            key="reg_aov"
        )

    if st.button("Predict Future Spending"):

        prediction = predict_customer_spending(
            recency,
            frequency,
            monetary,
            total_quantity,
            average_order_value
        )

        st.subheader("Prediction Result")

        st.success("Future Spending Predicted Successfully!")

        st.metric(
            "Predicted Future Spending",
            f"£{prediction:,.2f}"
        )


elif page == "Customer Segmentation":

    st.title("👥 Customer Segmentation")

    st.write(
        "Identify customer groups based on purchasing behavior "
        "using K-Means Clustering."
    )

    st.subheader("Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        recency = st.number_input(
            "Recency (Days)", min_value=0, value=10,
            key="cluster_recency"
        )

        frequency = st.number_input(
            "Frequency", min_value=1, value=6,
            key="cluster_frequency"
        )

        monetary = st.number_input(
            "Monetary (£)", min_value=0.0, value=4085.18,
            key="cluster_monetary"
        )

    with col2:
        total_quantity = st.number_input(
            "Total Quantity", min_value=1, value=2266,
            key="cluster_quantity"
        )

        average_order_value = st.number_input(
            "Average Order Value (£)",
            min_value=0.0, value=680.86,
            key="cluster_aov"
        )

    if st.button("Identify Customer Segment"):

        segment = predict_customer_segment(
            recency,
            frequency,
            monetary,
            total_quantity,
            average_order_value
        )

        st.subheader("Customer Segment Result")

        st.success(f"Customer Segment: {segment}")

