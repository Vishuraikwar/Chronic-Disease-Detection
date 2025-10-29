import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import warnings
from flask_cors import CORS
warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": ["http://localhost:3000", "http://127.0.0.1:3000"]}})

# Paths
DATA_PATH = "data/"
MODEL_PATH = "models/"

# Dictionary to store models and feature names
diseases = {
    "diabetes": {"file": "diabetes.csv", "target": "Outcome"},
    "heart": {"file": "heart.csv", "target": "target"},
    "kidney": {"file": "kidney_disease.csv", "target": "classification"}
}

# Ensure model folder exists
os.makedirs(MODEL_PATH, exist_ok=True)


def clean_kidney_dataset(df):
    """Special cleaning for kidney disease dataset."""
    df = df.replace("?", np.nan)
    df = df.apply(lambda x: x.astype(str).str.strip().str.replace("\t", "", regex=True))

    # Map categorical values to numbers
    for col in df.columns:
        df[col] = df[col].replace({
            "yes": 1, "no": 0,
            "present": 1, "notpresent": 0,
            "normal": 1, "abnormal": 0,
            "good": 1, "poor": 0,
            "ckd": 1, "notckd": 0
        })

    # Convert columns to numeric where possible
    df = df.apply(pd.to_numeric, errors="coerce")

    # Fill missing numeric values with mean
    df = df.fillna(df.mean(numeric_only=True))

    # Drop any remaining missing target rows
    df = df.dropna(subset=["classification"])

    return df


def train_and_save_models():
    """Train a simple Random Forest for each dataset and save it."""
    for disease, info in diseases.items():
        print(f"Training model for {disease}...")
        df = pd.read_csv(DATA_PATH + info["file"])

        # Custom cleaning for kidney dataset
        if disease == "kidney":
            df = clean_kidney_dataset(df)
        else:
            df = df.replace("?", np.nan)
            df = df.dropna()

        X = df.drop(columns=[info["target"]])
        y = df[info["target"]]

        # Encode target if not numeric
        if y.dtype == "object":
            y = y.map({"ckd": 1, "notckd": 0, "yes": 1, "no": 0}).fillna(y)

        # Convert X to numeric
        X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        accuracy = model.score(X_test, y_test)
        print(f"{disease.capitalize()} model accuracy: {accuracy:.2f}")

        # Save model and scaler
        joblib.dump(model, MODEL_PATH + f"{disease}_model.pkl")
        joblib.dump(scaler, MODEL_PATH + f"{disease}_scaler.pkl")

        print(f"{disease} model saved successfully.\n")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    disease = data.get("disease")
    features = data.get("features")

    if disease not in diseases:
        return jsonify({"error": "Invalid disease type"}), 400

    model_file = MODEL_PATH + f"{disease}_model.pkl"
    scaler_file = MODEL_PATH + f"{disease}_scaler.pkl"

    if not os.path.exists(model_file):
        return jsonify({"error": "Model not found. Train first."}), 400

    model = joblib.load(model_file)
    scaler = joblib.load(scaler_file)

    X = np.array(features).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prob = model.predict_proba(X_scaled)[0][1]
    prediction = int(prob > 0.5)

    return jsonify({
        "disease": disease,
        "risk_score": round(prob * 100, 2),
        "prediction": "Positive" if prediction == 1 else "Negative"
    })

@app.route("/")
def home():
    return jsonify({"message": "Backend connected successfully!"})
if __name__ == "__main__":
    # Train models only if not already saved
    if not (os.path.exists("models/diabetes.pkl") and os.path.exists("models/heart.pkl") and os.path.exists("models/kidney.pkl")):
        train_and_save_models()
    else:
        print("✅ Models already trained — loading from saved files.")
        load_models()

    app.run(debug=False, host="127.0.0.1", port=5000)