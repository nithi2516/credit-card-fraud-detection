# 🛡️ Enterprise Credit Card Fraud Detection & Risk Analytics Platform

An advanced machine learning and analytics platform for detecting fraudulent credit card transactions using predictive modeling and interactive visualizations.

---

## 🚀 Features

✅ Fraud Detection using Machine Learning

✅ Interactive Analytics Dashboard

✅ Real-Time Transaction Analysis

✅ Fraud Risk Scoring

✅ Feature Importance Analysis

✅ Fraud Activity Monitoring

✅ Correlation Heatmap

✅ KPI Metrics Dashboard

✅ Probability-Based Fraud Prediction

---

## 📊 Dashboard Preview

### Executive Dashboard
- Total Transactions
- Fraud Cases
- Fraud Rate
- Transaction Volume
- Risk Gauge

### Analytics Center
- Fraud Distribution
- Transaction Amount Analysis
- Fraud Activity by Hour
- Correlation Heatmap
- Feature Importance

### Prediction Center
- Fraud Probability Score
- Risk Assessment
- Prediction Confidence Charts

---

## 🧠 Machine Learning Model

The project uses a Random Forest Classifier trained on historical transaction data.

### Features Used

- Time
- Amount
- V1 – V28 PCA Components

### Target Variable

| Class | Description |
|---------|---------|
| 0 | Legitimate Transaction |
| 1 | Fraudulent Transaction |

---

## 🛠️ Technology Stack

| Category | Technologies |
|-----------|-------------|
| Language | Python |
| ML | Scikit-Learn |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Model Storage | Joblib |

---

## 📂 Project Structure

```text
credit_card_fraud_detection/

├── creditcard.csv
├── fraud_model.pkl
├── train.py
├── app.py
├── requirements.txt
└── README.md