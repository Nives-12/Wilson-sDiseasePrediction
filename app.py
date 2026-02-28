from flask import Flask, render_template, request
import torch
import pandas as pd
from src.multimodal_model import TabularModel
from src.rag_module import RAGHelper

app = Flask(__name__)

MODEL_PATH = "saved_models/best_model_3features.pth"

INPUT_FEATURES = ["age", "wbc", "rbc"]

# Load Model
model = TabularModel(len(INPUT_FEATURES))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Load RAG
rag_helper = RAGHelper()
rag_helper.build_index()


def predict(input_features):
    data = []

    for feature in INPUT_FEATURES:
        value = input_features.get(feature)
        if value is None:
            value = 0.0
        data.append(value)

    df = pd.DataFrame([data], columns=INPUT_FEATURES)

    with torch.no_grad():
        inputs = torch.tensor(df.values).float()
        outputs = model(inputs)
        prediction = torch.argmax(outputs, dim=1).item()

    return prediction


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    answer = None
    error = None

    if request.method == "POST":
        try:
            input_data = {}

            for feature in INPUT_FEATURES:
                val = request.form.get(feature)
                input_data[feature] = float(val) if val else 0.0

            question = request.form.get("question", "").strip()

            prediction = predict(input_data)

            if question:
                answer = rag_helper.generate_answer(question)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        answer=answer,
        error=error,
        input_features=INPUT_FEATURES
    )


if __name__ == "__main__":
    app.run(debug=True)