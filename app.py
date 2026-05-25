from flask import Flask, render_template, request, jsonify
import pickle
import json
import random

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load intents
with open("intents.json") as file:
    intents = json.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot_response():

    user_message = request.form["msg"]

    # Convert message to vector
    X = vectorizer.transform([user_message])

    # Predict intent
    tag = model.predict(X)[0]

    # Find response
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            response = random.choice(intent["responses"])
            return jsonify({"response": response})

    return jsonify({"response": "Sorry, I didn't understand."})

if __name__ == "__main__":
    app.run(debug=True)