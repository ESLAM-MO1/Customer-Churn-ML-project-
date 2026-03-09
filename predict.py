import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "models/churn_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models/scaler.pkl"))
feature_names = joblib.load(os.path.join(BASE_DIR, "models/feature_names.pkl"))
# Create empty dataframe with correct columns
new_customer = pd.DataFrame(columns=feature_names)

new_customer_raw = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 80,
    "TotalCharges": 400,
    "ChargesPerMonth": 400/6,
    "HighCharges": 1,
    "LongTerm": 0
}])
#
new_customer_encoded = pd.get_dummies(new_customer_raw)
new_customer_encoded = new_customer_encoded.reindex(columns=feature_names, fill_value=0)
new_customer_scaled = scaler.transform(new_customer_encoded)

prediction = model.predict(new_customer_scaled)

print("Prediction:", prediction[0])

if prediction[0] == 1:
    print("Customer is likely to churn.")
else:
    print("Customer is likely to stay.")