# 🏥 Health Care Premium Prediction

A Machine Learning web application that predicts the estimated annual health insurance premium based on a user's demographic, financial, and health-related information.

Built using **Python**, **Scikit-learn**, **XGBoost**, and **Streamlit**.

---

## 📌 Project Overview

This application predicts the annual health insurance premium using Machine Learning models trained on health insurance data.

The application automatically selects the appropriate prediction model based on the user's age:

- 👶 **Young Model** (Age ≤ 25)
- 👨 **Rest Model** (Age > 25)

The prediction is displayed instantly through a user-friendly Streamlit web application.

---

## 🚀 Features

- Predict annual health insurance premium
- Automatic model selection based on age
- Clean and interactive Streamlit interface
- Data preprocessing and feature engineering
- Risk score calculation from medical history
- Automatic feature scaling
- Real-time prediction

---

## 📂 Project Structure

```text
Health_Care_Premium/
│
|
├── artifacts/
│   ├── model_rest.pkl
│   ├── model_young.pkl
│   ├── scaler_rest.pkl
│   └── scaler_young.pkl
│
├── notebooks/
│   ├── data_segmentation.ipynb
│   |── ml_premium_prediction_rest_with_gr.ipynb
|   |── ml_premium_prediction_rest.ipynb
|   |── ml_premium_prediction_young_with_gr.ipynb
|   └── ml_premium_prediction.ipynb
│
├── app.py
├── prediction_helper.py
├── requirements.txt
├── runtime.txt
├── README.md
└── .gitignore
```

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

---

## 📊 Input Features

- Age
- Gender
- Number of Dependants
- Annual Income
- Insurance Plan
- Employment Status
- BMI Category
- Smoking Status
- Region
- Marital Status
- Medical History
- Genetical Risk

---


## 📈 Machine Learning Workflow

- Data Cleaning
- Feature Engineering
- Feature Encoding
- Risk Score Calculation
- Feature Scaling
- Model Training
- Model Evaluation
- Model Deployment using Streamlit

---

