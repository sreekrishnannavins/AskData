import json

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from model import predict_intent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


def records(frame):
    return json.loads(frame.to_json(orient="records"))


def read_file():
    file = request.files["file"]
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")


@app.get("/")
def home():
    return send_from_directory("web", "index.html")


@app.post("/api/data")
def data_route():
    try:
        data = read_file()
    except Exception:
        return jsonify(error="This file could not be read as a CSV.")
    numbers = list(data.select_dtypes(include="number").columns)
    texts = list(data.select_dtypes(exclude="number").columns)
    if not numbers or not texts:
        return jsonify(error="The file needs at least one text column and one number column.")

    question = request.form.get("question", "").strip().lower()
    group = request.form.get("group") or texts[0]
    value = request.form.get("value") or numbers[0]
    intent = "sum"

    if question:
        group = next((c for c in texts if c.lower() in question), None)
        if group is None:
            return jsonify(error="Mention one of these columns: " + ", ".join(texts))
        value = next((c for c in numbers if c.lower() in question), numbers[0])
        intent = predict_intent(question)
        if "average" in question:
            intent = "mean"
    if group not in texts or value not in numbers:
        group, value = texts[0], numbers[0]

    operation = "mean" if intent == "mean" else "sum"
    result = data.groupby(group, sort=False)[value].agg(operation).dropna().reset_index()
    result.columns = ["name", "value"]

    answer = ""
    if question and len(result):
        if intent in ("highest", "lowest"):
            pick = result.value.idxmax() if intent == "highest" else result.value.idxmin()
            row = result.loc[pick]
            answer = f"{row['name']} has the {intent} {value}: {row['value']:,.0f}"
        else:
            word = "Average" if operation == "mean" else "Total"
            answer = f"{word} {value} for each {group}"

    return jsonify(rows=len(data), columns=list(data.columns), texts=texts, numbers=numbers,
                   preview=records(data.head(8)), group=group, value=value,
                   chart=records(result.head(30)), answer=answer)


if __name__ == "__main__":
    app.run(port=5051)
