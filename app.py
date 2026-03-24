from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re
import string
import os

app = Flask(__name__)
CORS(app)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def textprocess(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data["article"]

    processed = textprocess(text)
    vector = vectorizer.transform([processed])

    prediction = model.predict(vector)[0]

    label = "True Article" if prediction == 1 else "Fake Article"

    return jsonify({"result": label})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)