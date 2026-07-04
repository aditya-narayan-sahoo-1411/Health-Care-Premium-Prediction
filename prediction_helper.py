import pandas as pd
import joblib

model_young = joblib.load("artifacts/model_young.pkl")
model_rest = joblib.load("artifacts/model_rest.pkl")

scaler_young = joblib.load("artifacts/scaler_young.pkl")
scaler_rest = joblib.load("artifacts/scaler_rest.pkl")


# ---------------------------------------------------
# Calculate Medical Risk Score
# ---------------------------------------------------

def calculate_normalized_risk(medical_history):

    risk_scores = {
        "diabetes": 6,
        "heart disease": 8,
        "high blood pressure": 6,
        "thyroid": 5,
        "no disease": 0,
        "none": 0
    }

    diseases = medical_history.lower().split(" & ")

    total_risk_score = sum(
        risk_scores.get(disease, 0)
        for disease in diseases
    )

    normalized_risk_score = total_risk_score / 14

    return normalized_risk_score
# ---------------------------------------------------
# Preprocess User Input
# ---------------------------------------------------

def preprocess_input(input_dict):

    expected_columns = [
        'age',
        'number_of_dependants',
        'income_level',
        'income_lakhs',
        'insurance_plan',
        'genetical_risk',
        'normalized_risk_score',
        'gender_Male',
        'region_Northwest',
        'region_Southeast',
        'region_Southwest',
        'marital_status_Unmarried',
        'bmi_category_Obesity',
        'bmi_category_Overweight',
        'bmi_category_Underweight',
        'smoking_status_Occasional',
        'smoking_status_Regular',
        'employment_status_Salaried',
        'employment_status_Self-Employed'
    ]

    insurance_encoding = {
        "Bronze": 1,
        "Silver": 2,
        "Gold": 3
    }

    df = pd.DataFrame(0, index=[0], columns=expected_columns)

    # Numerical Features
    df["age"] = input_dict["Age"]
    df["number_of_dependants"] = input_dict["Number of Dependants"]
    df["income_lakhs"] = input_dict["Income in Lakhs"]
    df["insurance_plan"] = insurance_encoding[input_dict["Insurance Plan"]]
    df["genetical_risk"] = input_dict["Genetical Risk"]

    # Medical Risk Score
    df["normalized_risk_score"] = calculate_normalized_risk(
        input_dict["Medical History"]
    )

    # Gender
    if input_dict["Gender"] == "Male":
        df["gender_Male"] = 1

    # Region
    if input_dict["Region"] == "Northwest":
        df["region_Northwest"] = 1

    elif input_dict["Region"] == "Southeast":
        df["region_Southeast"] = 1

    elif input_dict["Region"] == "Southwest":
        df["region_Southwest"] = 1

    # Marital Status
    if input_dict["Marital Status"] == "Unmarried":
        df["marital_status_Unmarried"] = 1

    # BMI
    if input_dict["BMI Category"] == "Obesity":
        df["bmi_category_Obesity"] = 1

    elif input_dict["BMI Category"] == "Overweight":
        df["bmi_category_Overweight"] = 1

    elif input_dict["BMI Category"] == "Underweight":
        df["bmi_category_Underweight"] = 1

    # Smoking
    if input_dict["Smoking Status"] == "Occasional":
        df["smoking_status_Occasional"] = 1

    elif input_dict["Smoking Status"] == "Regular":
        df["smoking_status_Regular"] = 1

    # Employment
    if input_dict["Employment Status"] == "Salaried":
        df["employment_status_Salaried"] = 1

    elif input_dict["Employment Status"] == "Self-Employed":
        df["employment_status_Self-Employed"] = 1

    return df
# ---------------------------------------------------
# Scale Input Features
# ---------------------------------------------------

def handle_scaling(age, df):

    # Select scaler based on age
    if age <= 25:
        scaler_object = scaler_young
    else:
        scaler_object = scaler_rest

    scaler = scaler_object["scaler"]
    cols_to_scale = scaler_object["cols_to_scale"]

    # Temporary column required because the scaler was trained with it
    if "income_level" not in df.columns:
        df["income_level"] = None

    # Scale only the required columns
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    # Remove temporary column before prediction
    if "income_level" in df.columns:
        df.drop("income_level", axis=1, inplace=True)

    return df
# ---------------------------------------------------
# Predict Premium
# ---------------------------------------------------

def predict(input_dict):

    # Preprocess user input
    input_df = preprocess_input(input_dict)

    # Scale data
    input_df = handle_scaling(input_dict["Age"], input_df)

    # Select model
    if input_dict["Age"] <= 25:
        prediction = model_young.predict(input_df)
    else:
        prediction = model_rest.predict(input_df)

    return (prediction[0])
