"""
Sentiment Analysis on Product Reviews
Dataset: Fine-grained Sentiment Data Set (Tackstrom & McDonald, 2011)
         294 product reviews (books, dvds, electronics, music, videogames)
         with sentence-level labels.
Task:    classify a review sentence as positive or negative.

Run:  python sentiment_analysis.py
Needs: numpy, pandas, scikit-learn, matplotlib
Put finegrained.txt in the same folder (from
https://github.com/oscartackstrom/sentence-sentiment-data/blob/master/data/finegrained.txt)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

SEED = 42

# ------------------------------------------------------------------ 1. LOAD
def load(path="finegrained.txt"):
    rows, doc, domain = [], None, None
    lines = open(path, encoding="utf-8").read().split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == "":
            i += 1
            continue
        # a review starts with a header: DOCID line, then DOMAIN<tab>STARS line
        if "\t" not in line and i + 1 < len(lines) and "\t" in lines[i + 1] \
                and lines[i + 1].split("\t")[0] in ("books", "dvds", "electronics", "music", "videogames"):
            doc = line.strip()
            domain, stars = lines[i + 1].split("\t")
            i += 2
            continue
        label, text = line.split("\t", 1)
        rows.append((doc, domain, label, text.strip()))
        i += 1
    return pd.DataFrame(rows, columns=["doc", "domain", "label", "text"])

df = load()
print("Sentences:", len(df), " Reviews:", df.doc.nunique())
print(df.label.value_counts().to_string())

# keep clearly positive / negative sentences for binary sentiment classification
data = df[df.label.isin(["pos", "neg"])].copy()
data["y"] = (data.label == "pos").astype(int)
print("\nBinary data:", len(data), "sentences from", data.doc.nunique(), "reviews")
print(data.y.value_counts().rename({1: "positive", 0: "negative"}).to_string())

# ------------------------------------------------------------------ 2. SPLIT
# split by REVIEW so sentences of one review never appear in both train and test
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr, te = next(gss.split(data, groups=data.doc))
train, test = data.iloc[tr], data.iloc[te]
print("\nTrain:", len(train), "sentences |", train.doc.nunique(), "reviews")
print("Test :", len(test), "sentences |", test.doc.nunique(), "reviews")

# ------------------------------------------------------------------ 3. MODELS
def run(name, vec, model):
    Xtr = vec.fit_transform(train.text)
    Xte = vec.transform(test.text)
    model.fit(Xtr, train.y)
    pred = model.predict(Xte)
    return {
        "model": name,
        "accuracy": accuracy_score(test.y, pred),
        "precision": precision_score(test.y, pred),
        "recall": recall_score(test.y, pred),
        "f1": f1_score(test.y, pred),
    }, vec, model, pred

experiments = [
    ("Naive Bayes + TF-IDF (stop words removed)",
     TfidfVectorizer(lowercase=True, stop_words="english"), MultinomialNB()),
    ("Naive Bayes + TF-IDF (stop words kept)",
     TfidfVectorizer(lowercase=True), MultinomialNB()),
    ("Logistic Regression + TF-IDF (stop words kept)",
     TfidfVectorizer(lowercase=True), LogisticRegression(max_iter=1000, random_state=SEED)),
    ("Logistic Regression + TF-IDF unigrams+bigrams",
     TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2),
     LogisticRegression(max_iter=1000, random_state=SEED)),
]

results, fitted = [], {}
for name, vec, model in experiments:
    res, v, m, p = run(name, vec, model)
    results.append(res)
    fitted[name] = (v, m, p)

# majority-class baseline
majority = int(train.y.mean() >= 0.5)
base_pred = np.full(len(test), majority)
results.insert(0, {
    "model": "Baseline: always predict the majority class",
    "accuracy": accuracy_score(test.y, base_pred),
    "precision": precision_score(test.y, base_pred, zero_division=0),
    "recall": recall_score(test.y, base_pred, zero_division=0),
    "f1": f1_score(test.y, base_pred, zero_division=0)})

res_df = pd.DataFrame(results).round(3)
print("\nRESULTS (test set)\n", res_df.to_string(index=False))
res_df.to_csv("results.csv", index=False)

# best model = highest F1
best_name = max(fitted, key=lambda k: f1_score(test.y, fitted[k][2]))
vec, model, pred = fitted[best_name]
print("\nBest model:", best_name)

# ------------------------------------------------------------------ 4. FIGURES
# 4a class distribution
fig, ax = plt.subplots(figsize=(4.6, 3.2))
counts = data.y.value_counts().sort_index()
ax.bar(["Negative", "Positive"], counts.values, color=["#C0504D", "#2F7D6D"])
for i, v in enumerate(counts.values):
    ax.text(i, v + 15, str(v), ha="center")
ax.set_ylabel("Number of sentences")
ax.set_title("Class distribution")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig_class_distribution.png", dpi=200); plt.close(fig)

# 4b confusion matrix of best model
cm = confusion_matrix(test.y, pred)
fig, ax = plt.subplots(figsize=(4.2, 3.6))
ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(
    ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Confusion matrix (test set)")
fig.tight_layout(); fig.savefig("fig_confusion_matrix.png", dpi=200); plt.close(fig)
print("Confusion matrix [[TN FP],[FN TP]]:", cm.tolist())

# 4c model comparison
fig, ax = plt.subplots(figsize=(6.6, 3.6))
short = ["Majority\nbaseline", "NB\n(no stop)", "NB\n(stop kept)", "LogReg\nunigram", "LogReg\nuni+bigram"]
ax.bar(short, res_df["f1"], color=["#9AA5B1"] + ["#1F7A7A"] * 4)
for i, v in enumerate(res_df["f1"]):
    ax.text(i, v + 0.01, f"{v:.2f}", ha="center")
ax.set_ylim(0, 1); ax.set_ylabel("F1-score (positive class)")
ax.set_title("Model comparison on the test set")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig_model_comparison.png", dpi=200); plt.close(fig)

# 4d most informative words (Logistic Regression)
lr_name = "Logistic Regression + TF-IDF (stop words kept)"
v_lr, m_lr, _ = fitted[lr_name]
words = np.array(v_lr.get_feature_names_out())
coef = m_lr.coef_[0]
top_pos = np.argsort(coef)[-10:][::-1]
top_neg = np.argsort(coef)[:10]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
axes[0].barh(words[top_pos][::-1], coef[top_pos][::-1], color="#2F7D6D")
axes[0].set_title("Words pushing towards positive")
axes[1].barh(words[top_neg][::-1], -coef[top_neg][::-1], color="#C0504D")
axes[1].set_title("Words pushing towards negative")
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig_top_words.png", dpi=200); plt.close(fig)
print("Top positive words:", list(words[top_pos]))
print("Top negative words:", list(words[top_neg]))

# ------------------------------------------------------------------ 5. EXTRA CHECKS
# per-domain accuracy of the best model
Xte = vec.transform(test.text)
test = test.assign(pred=pred)
dom = test.groupby("domain").apply(lambda d: pd.Series({
    "sentences": len(d), "accuracy": accuracy_score(d.y, d.pred)})).round(3)
print("\nAccuracy by product domain:\n", dom.to_string())
dom.to_csv("results_by_domain.csv")

# a few misclassified sentences for error analysis
wrong = test[test.y != test.pred].head(6)
print("\nSample errors:")
for _, r in wrong.iterrows():
    print(f"  true={'pos' if r.y else 'neg'} pred={'pos' if r.pred else 'neg'} | {r.text[:110]}")

# a few new sentences (written by the author) as a demonstration
demo = ["The battery life is excellent and the screen is very sharp.",
        "The product stopped working after two days, a waste of money.",
        "Delivery was quick and the quality is great.",
        "I would not recommend this phone, the camera is terrible."]
demo_pred = model.predict(vec.transform(demo))
print("\nDemo predictions:")
for s, p in zip(demo, demo_pred):
    print(f"  {'positive' if p else 'negative':8s} | {s}")

# dump summary numbers for the report
summary = {
    "sentences_total": int(len(df)), "reviews_total": int(df.doc.nunique()),
    "binary_sentences": int(len(data)), "pos": int(data.y.sum()), "neg": int((1 - data.y).sum()),
    "train_sentences": int(len(train)), "test_sentences": int(len(test)),
    "train_reviews": int(train.doc.nunique()), "test_reviews": int(test.doc.nunique()),
    "best_model": best_name, "confusion_matrix": cm.tolist(),
    "top_pos": list(words[top_pos]), "top_neg": list(words[top_neg]),
    "demo": [[s, "positive" if p else "negative"] for s, p in zip(demo, demo_pred)],
}
json.dump(summary, open("summary.json", "w"), indent=1)
