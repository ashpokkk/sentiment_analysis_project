# ============================================================
#  SENTIMENTIQ - Flask Backend
# ============================================================

from flask import Flask, render_template, request, jsonify
import pickle
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for servers
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO
import base64

app = Flask(__name__)

# ── Load model & vectorizer once at startup ─────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "sentiment_model.pkl")
VEC_PATH   = os.path.join(BASE_DIR, "..", "model", "vectorizer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VEC_PATH, "rb") as f:
    vectorizer = pickle.load(f)


# ── Helper: clean text ──────────────────────────────────────
def clean_text(text):
    return str(text).lower().strip()


# ── Helper: predict single review ──────────────────────────
def predict_sentiment(text):
    cleaned = clean_text(text)
    vec     = vectorizer.transform([cleaned])
    pred    = model.predict(vec)[0]
    proba   = model.predict_proba(vec)[0]
    classes = model.classes_.tolist()
    probs   = {cls: round(float(prob) * 100, 1) for cls, prob in zip(classes, proba)}
    return pred, probs


# ── Helper: generate chart as base64 image ─────────────────
def generate_pie_chart(counts):
    labels = list(counts.keys())
    sizes  = list(counts.values())
    colors = ["#6C63FF", "#FF6584", "#43E97B"]

    fig, ax = plt.subplots(figsize=(5, 5))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2}
    )
    for text in autotexts:
        text.set_fontsize(12)
        text.set_color("white")
    ax.set_title("Sentiment Distribution", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format="png", transparent=True, dpi=130)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_bar_chart(counts):
    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#6C63FF", "#FF6584", "#43E97B"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.5)
    ax.set_title("Review Count by Sentiment", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Reviews")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format="png", transparent=True, dpi=130)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# ============================================================
#  ROUTES
# ============================================================

# ── Home ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ── Single Review Analysis ───────────────────────────────────
@app.route("/analyze", methods=["POST"])
def analyze():
    data   = request.get_json()
    review = data.get("review", "").strip()

    if not review:
        return jsonify({"error": "Please enter a review."}), 400

    pred, probs = predict_sentiment(review)

    return jsonify({
        "prediction": pred,
        "probabilities": probs
    })


# ── Upload CSV & Analyze ─────────────────────────────────────
@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        df = pd.read_csv(file)
    except Exception:
        return jsonify({"error": "Could not read CSV. Make sure it's a valid file."}), 400

    # Find the review column automatically
    text_col = None
    for col in df.columns:
        if "review" in col.lower() or "text" in col.lower() or "comment" in col.lower():
            text_col = col
            break

    if text_col is None:
        text_col = df.columns[0]  # fallback to first column

    reviews = df[text_col].dropna().tolist()

    if len(reviews) == 0:
        return jsonify({"error": "No reviews found in the file."}), 400

    # Predict all reviews
    predictions = []
    for review in reviews[:200]:  # cap at 200 for performance
        pred, probs = predict_sentiment(str(review))
        predictions.append({
            "review": str(review)[:120],
            "prediction": pred,
            "probabilities": probs
        })

    # Count sentiments
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for p in predictions:
        counts[p["prediction"]] += 1

    total = len(predictions)
    percentages = {k: round(v / total * 100, 1) for k, v in counts.items()}

    pie_chart = generate_pie_chart(counts)
    bar_chart = generate_bar_chart(counts)

    return jsonify({
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "predictions": predictions[:20],  # show first 20 in table
        "pie_chart": pie_chart,
        "bar_chart": bar_chart
    })


# ── Search by keyword ────────────────────────────────────────
@app.route("/search", methods=["POST"])
def search():
    if "file" not in request.files:
        return jsonify({"error": "Please upload a CSV file."}), 400

    file    = request.files["file"]
    keyword = request.form.get("keyword", "").strip().lower()

    if not keyword:
        return jsonify({"error": "Please enter a search keyword."}), 400

    try:
        df = pd.read_csv(file)
    except Exception:
        return jsonify({"error": "Could not read CSV file."}), 400

    # Find text column
    text_col = None
    for col in df.columns:
        if "review" in col.lower() or "text" in col.lower() or "comment" in col.lower():
            text_col = col
            break
    if text_col is None:
        text_col = df.columns[0]

    # Filter rows containing keyword
    mask    = df[text_col].astype(str).str.lower().str.contains(keyword, na=False)
    matched = df[mask].copy()

    if len(matched) == 0:
        return jsonify({"error": f"No reviews found containing '{keyword}'."}), 404

    reviews = matched[text_col].dropna().tolist()

    predictions = []
    for review in reviews[:200]:
        pred, probs = predict_sentiment(str(review))
        predictions.append({
            "review": str(review)[:120],
            "prediction": pred,
            "probabilities": probs
        })

    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for p in predictions:
        counts[p["prediction"]] += 1

    total       = len(predictions)
    percentages = {k: round(v / total * 100, 1) for k, v in counts.items()}
    pie_chart   = generate_pie_chart(counts)
    bar_chart   = generate_bar_chart(counts)

    return jsonify({
        "keyword": keyword,
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "predictions": predictions[:20],
        "pie_chart": pie_chart,
        "bar_chart": bar_chart
    })


# ============================================================
if __name__ == "__main__":
    app.run(debug=True)
