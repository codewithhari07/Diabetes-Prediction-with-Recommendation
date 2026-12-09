from flask import Flask, request, render_template, jsonify
import numpy as np
import pickle
from xgboost import XGBClassifier
from utils.recommend import get_recommendation
import pandas as pd
from chatbot import ask_ai

app = Flask(__name__)

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Load files

model = XGBClassifier()
model.load_model("model.json")
with open("scaler.pkl", "rb") as scaler_file:
    scaler = pickle.load(scaler_file)
with open("threshold.pkl", "rb") as threshold_file:
    threshold = pickle.load(threshold_file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods = ["GET", "POST"])
def predict():

    raw_features = [request.form.get(column, "").strip() for column in FEATURE_COLUMNS]
    if any(value == "" for value in raw_features):
        return render_template(
            "index.html",
            error="Please enter a value for every health detail.",
        ), 400

    try:
        features = [float(value) for value in raw_features]
    except ValueError:
        return render_template(
            "index.html",
            error="Please enter valid numbers for every health detail.",
        ), 400

    if not np.isfinite(features).all():
        return render_template(
            "index.html",
            error="Health detail values must be finite numbers.",
        ), 400

    # Reshape and Scale
    input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

    input_scale = scaler.transform(input_df)

    # Get probability
    prob = model.predict_proba(input_scale)[0][1]
    
    # Apply threshold
    prediction = 1 if prob >= threshold else 0

     # convert to dictionary for recommendation
    input_dict = dict(zip(FEATURE_COLUMNS, features))

    # get recommendation
    rec = get_recommendation(input_dict)

    #Result
    if prediction == 1:
        result = "High Risk of Diabetes" 
        # ai_response = ask_ai(input_dict, result)
    else:
        result = "Low Risk of Diabetes" 

    return render_template("index.html", prediction = result, probability = round(prob, 2), recommendation = rec)


#For Chatbot
@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send the question as a JSON object."}), 400

    question = data.get("question")
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "Please enter a question."}), 400

    # You can later pass patient data here too
    patient_data = {}

    prediction = ""

    answer, sources = ask_ai(
        patient_data,
        prediction,
        question.strip()
    )

    return jsonify({
        "answer": answer,
        "sources": sources
    })


if __name__ == "__main__":
    app.run(debug= True, use_reloader = True, threaded=False)