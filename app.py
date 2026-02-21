from flask import Flask, render_template, request
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model and tokenizer
model = tf.keras.models.load_model("spam_lstm_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 100  # must be same as training

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        # ✅ FIX: correct form field name
        text = request.form.get("email_text")

        if text:
            seq = tokenizer.texts_to_sequences([text])
            padded = pad_sequences(seq, maxlen=MAX_LEN)

            prob = model.predict(padded)[0][0]

            if prob > 0.5:
                prediction = "Spam"
                confidence = round(prob * 100, 2)
            else:
                prediction = "Not Spam"
                confidence = round((1 - prob) * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)