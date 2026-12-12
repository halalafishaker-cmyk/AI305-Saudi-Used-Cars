
from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load saved models
regression_model = joblib.load("best_regression_model.pkl")
gear_model = joblib.load("best_gear_type_model.pkl")
options_model = joblib.load("best_options_model.pkl")


# Regression endpoint
@app.route("/predict_regression", methods=["POST"])
def predict_regression():

    data = pd.DataFrame([request.get_json()])

    X = data[regression_model["preprocessor"].feature_names_in_]

    X = regression_model["preprocessor"].transform(X)

    if hasattr(X, "toarray"):
        X = X.toarray()

    prediction = regression_model["model"].predict(X)

    return jsonify({
        "Predicted Price": round(float(prediction[0]), 2)
    })


# Classification endpoint
@app.route("/predict_classification", methods=["POST"])
def predict_classification():

    data = pd.DataFrame([request.get_json()])

    X_gear = data[gear_model.feature_names_in_]
    X_options = data[options_model.feature_names_in_]

    gear = gear_model.predict(X_gear)
    options = options_model.predict(X_options)

    return jsonify({
        "Predicted Gear Type": str(gear[0]),
        "Predicted Options": str(options[0])
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
