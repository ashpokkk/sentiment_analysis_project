print("SCRIPT STARTED")

import pandas as pd
print("pandas ok")

import numpy as np
print("numpy ok")

import matplotlib.pyplot as plt
print("matplotlib ok")

import seaborn as sns
print("seaborn ok")

import pickle, os
print("pickle/os ok")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
print("sklearn ok")

df = pd.read_csv("data/movie_reviews.csv")
print(f"CSV loaded! Shape: {df.shape}")
 
# ── 0. Make sure output folders exist ───────────────────────
os.makedirs("model", exist_ok=True)
os.makedirs("charts", exist_ok=True)
 

# ============================================================
# BLOCK 1 — LOAD THE DATA
# ============================================================
# We read our CSV and immediately check it looks right.
 
df = pd.read_csv("data/movie_reviews.csv")
 
print("=" * 55)
print("  DATASET OVERVIEW")
print("=" * 55)
print(f"  Total reviews    : {len(df)}")
print(f"  Columns          : {list(df.columns)}")
print(f"\n  Class distribution:")
print(df["sentiment"].value_counts().to_string())
print("=" * 55)
 
 
# ============================================================
# BLOCK 2 — BASIC TEXT CLEANING
# ============================================================
# We lowercase everything so "Good" and "good" are the same word.
# We also strip leading/trailing whitespace.
# (We keep punctuation for now — TF-IDF handles the rest.)
 
def clean_text(text):
    text = str(text).lower().strip()
    return text
 
df["review_clean"] = df["review"].apply(clean_text)
 
 
# ============================================================
# BLOCK 3 — SPLIT INTO TRAINING AND TEST SETS
# ============================================================
# 80% of data trains the model, 20% tests it.
# stratify=y makes sure each split has equal positive/negative/neutral.
# random_state=42 means you get the same split every time you run it.
 
X = df["review_clean"]
y = df["sentiment"]
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
 
print(f"\n  Training samples : {len(X_train)}")
print(f"  Testing samples  : {len(X_test)}")
 
 
# ============================================================
# BLOCK 4 — TF-IDF VECTORIZER
# ============================================================
# Machine learning models can't read text — they need numbers.
# TF-IDF converts each review into a vector of numbers.
#
# TF  = Term Frequency     → how often a word appears in THIS review
# IDF = Inverse Doc Freq   → how rare that word is across ALL reviews
#
# Words like "the", "is", "a" appear everywhere → low IDF → low score
# Words like "masterpiece", "dreadful" are rare → high IDF → high score
#
# max_features=5000  : only keep the top 5000 most useful words
# ngram_range=(1,2)  : also capture two-word phrases like "not good"
 
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),      # unigrams + bigrams
    stop_words="english"     # removes "the", "is", "a" etc.
)
 
# IMPORTANT: fit_transform on TRAIN only, transform on TEST
# If we fit on test data too, the model "cheats" — it's called data leakage
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)
 
print(f"\n  Vocabulary size  : {len(vectorizer.vocabulary_)}")
 
 
# ============================================================
# BLOCK 5 — TRAIN THE MODEL
# ============================================================
# Logistic Regression is our classifier.
# Despite the name, it's used for CLASSIFICATION not regression.
# It learns the probability that a review belongs to each class.
#
# max_iter=1000 : give it enough iterations to fully converge
# C=1.0         : regularization strength (controls overfitting)
 
model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
model.fit(X_train_vec, y_train)
 
print("\n  Model training complete!")
 
 
# ============================================================
# BLOCK 6 — EVALUATE THE MODEL
# ============================================================
 
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
 
print("\n" + "=" * 55)
print("  MODEL EVALUATION")
print("=" * 55)
print(f"  Accuracy: {accuracy * 100:.2f}%")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred))
 
 
# ============================================================
# BLOCK 7 — VISUALIZATIONS
# ============================================================
 
# --- Chart 1: Class Distribution (Training Data) ---
plt.figure(figsize=(7, 5))
colors = ["#2ecc71", "#e74c3c", "#3498db"]
df["sentiment"].value_counts().plot(
    kind="bar",
    color=colors,
    edgecolor="black",
    width=0.6
)
plt.title("Class Distribution in Training Data", fontsize=14, fontweight="bold")
plt.xlabel("Sentiment", fontsize=12)
plt.ylabel("Number of Reviews", fontsize=12)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/class_distribution.png", dpi=150)
plt.close()
print("\n  Saved: charts/class_distribution.png")
 
 
# --- Chart 2: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred, labels=["positive", "negative", "neutral"])
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["positive", "negative", "neutral"],
    yticklabels=["positive", "negative", "neutral"]
)
plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
plt.ylabel("Actual", fontsize=12)
plt.xlabel("Predicted", fontsize=12)
plt.tight_layout()
plt.savefig("charts/confusion_matrix.png", dpi=150)
plt.close()
print("  Saved: charts/confusion_matrix.png")
 
 
# --- Chart 3: Sentiment Pie Chart ---
sentiment_counts = df["sentiment"].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    colors=colors,
    startangle=140,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
plt.title("Sentiment Distribution (Pie Chart)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/sentiment_pie.png", dpi=150)
plt.close()
print("  Saved: charts/sentiment_pie.png")
 
 
# --- Chart 4: Accuracy Bar (per class from classification report) ---
from sklearn.metrics import precision_recall_fscore_support
 
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, y_pred,
    labels=["positive", "negative", "neutral"]
)
 
x = np.arange(3)
width = 0.25
labels = ["Positive", "Negative", "Neutral"]
 
fig, ax = plt.subplots(figsize=(9, 6))
ax.bar(x - width, precision, width, label="Precision", color="#3498db", edgecolor="black")
ax.bar(x,         recall,    width, label="Recall",    color="#2ecc71", edgecolor="black")
ax.bar(x + width, f1,        width, label="F1-Score",  color="#e74c3c", edgecolor="black")
 
ax.set_title("Precision / Recall / F1 per Class", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score", fontsize=12)
ax.legend()
ax.axhline(y=accuracy, color="black", linestyle="--", linewidth=1, label=f"Overall Accuracy: {accuracy:.2f}")
plt.tight_layout()
plt.savefig("charts/per_class_metrics.png", dpi=150)
plt.close()
print("  Saved: charts/per_class_metrics.png")
 
 
# ============================================================
# BLOCK 8 — SAVE THE MODEL & VECTORIZER
# ============================================================
# We save both as .pkl files so Flask can load them instantly
# without retraining every time.
 
with open("model/sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)
 
with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
 
print("\n  Saved: model/sentiment_model.pkl")
print("  Saved: model/vectorizer.pkl")
 
 
# ============================================================
# BLOCK 9 — QUICK LIVE TEST
# ============================================================
# Let's test the model with a few sample reviews right here.
 
def predict_sentiment(text):
    cleaned = clean_text(text)
    vec     = vectorizer.transform([cleaned])
    pred    = model.predict(vec)[0]
    proba   = model.predict_proba(vec)[0]
    classes = model.classes_
 
    print(f"\n  Review   : \"{text}\"")
    print(f"  Prediction: {pred.upper()}")
    for cls, prob in zip(classes, proba):
        bar = "█" * int(prob * 20)
        print(f"  {cls:<10}: {prob*100:5.1f}%  {bar}")
 
print("\n" + "=" * 55)
print("  LIVE PREDICTION TEST")
print("=" * 55)
 
predict_sentiment("This movie was absolutely incredible and moving!")
predict_sentiment("Terrible film. I wasted two hours of my life.")
predict_sentiment("It was okay, not great but not bad either.")
 
print("\n" + "=" * 55)
print("  ALL DONE! Your model is trained and saved.")
print("=" * 55)