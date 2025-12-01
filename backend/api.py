from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)
CORS(app)  # allow React frontend to call this API

# Load model and features
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("features.pkl", "rb") as f:
    feature_cols = pickle.load(f)

@app.route("/", methods=["GET"])
def home():
    return {"message": "Loan Recovery Prediction API is running"}

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        # Read CSV into DataFrame
        data = pd.read_csv(file)

        # Keep original data for sending back
        original = data.copy()

        # Drop target column if present
        if "loan_status" in data.columns:
            data = data.drop("loan_status", axis=1)

        # One-hot encode like training
        data_encoded = pd.get_dummies(data, drop_first=True)

        # Ensure same feature columns as training
        for col in feature_cols:
            if col not in data_encoded.columns:
                data_encoded[col] = 0

        data_encoded = data_encoded[feature_cols]

        # Fill missing values
        data_encoded = data_encoded.fillna(data_encoded.median())

        # Predict
        proba = model.predict_proba(data_encoded)[:, 1]  # class 1 = repaid
        pred = model.predict(data_encoded)

        result_df = original.copy()
        result_df["Repayment_Probability_%"] = (proba * 100).round(2)
        result_df["Prediction_Label"] = np.where(
            result_df["Repayment_Probability_%"] >= 60,
            "Likely to Repay",
            "High-Risk Borrower"
        )

        # convert each row to dict
        results = result_df.to_dict(orient="records")

        return jsonify({"results": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
