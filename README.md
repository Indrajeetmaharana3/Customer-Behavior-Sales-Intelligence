
# Customer Behavior & Sales Intelligence System

An end-to-end Machine Learning project that analyzes customer purchasing behavior, predicts future spending, identifies repeat purchase probability, and segments customers using historical transaction data.

## Project Overview

This project uses the Online Retail dataset to transform transactional data into actionable customer and sales insights through three Machine Learning approaches:

- **Regression:** Predicts customer spending over the next 30-day period.
- **Classification:** Predicts whether a customer is likely to make another purchase within 30 days.
- **Clustering:** Segments customers based on purchasing behavior using K-Means.



## Dashboard Preview

![Customer Behavior and Sales Intelligence Dashboard](<screenshots/Screenshot%202026-11-29%20064539.png>)



## Model Performance

### 1. Customer Spending Prediction (Regression)

Best Model: Random Forest Regressor

| Metric    |  Score |
| --------- | -----: |
| MAE       | 379.26 |
| RMSE      | 759.31 |
| R² Score | 0.4391 |

### 2. Repeat Purchase Prediction (Classification)

Best Model: Random Forest Classifier

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 68.80% |
| Precision | 53.93% |
| Recall    | 54.71% |
| F1 Score  | 54.32% |

### 3. Customer Segmentation (Clustering)

Applied K-Means clustering to group customers based on purchasing behavior and RFM features.

## Technologies Used

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
Customer_Behavior_Sales_Intelligence/
│
├── data/
│   └── Online Retail.xlsx
│
├── models/
│   ├── Saved regression models
│   ├── Saved classification models
│   └── Saved clustering models
│
├── notebooks/
│   └── 01_EDA.ipynb
│
├── src/
│   ├── regression.py
│   ├── classification.py
│   └── clustering.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Modules

### 1. Customer Spending Prediction

- Predicts future customer spending.
- Uses historical RFM-based customer features.
- Compares multiple regression algorithms.

### 2. Repeat Purchase Prediction

- Predicts whether customers will purchase again within 30 days.
- Uses historical customer transaction behavior.
- Evaluates classification models.

### 3. Customer Segmentation

- Groups customers based on purchasing patterns.
- Uses K-Means clustering.
- Helps identify different customer behavior segments.

## Dataset

**Online Retail Dataset** — UCI Machine Learning Repository.

The dataset contains transactional records from a UK-based online retailer between December 2010 and December 2011.

## Run Locally

1. Clone this repository.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Goals

- Understand customer purchasing patterns.
- Predict future customer spending.
- Identify potential repeat customers.
- Segment customers for better business decisions.
- Present machine learning insights through an interactive dashboard.

## Author

**Indrajeet Maharana**

Aspiring AI/ML Engineer
