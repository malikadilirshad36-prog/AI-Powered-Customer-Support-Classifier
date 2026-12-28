
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

df = pd.read_csv("data/processed/train_cleaned.csv")

X = df["clean_text"]
y = df["label"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=10000,
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": CalibratedClassifierCV(
        LinearSVC(max_iter=5000),
        cv=3
    )
}

results = {}
print("\nMODEL TRAINING STARTED\n")

for name, model in models.items():
    print("Training:", name)

    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_val_tfidf)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions, average="macro")

    results[name] = {
        "Accuracy": accuracy,
        "Macro F1": f1
    }

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(f1, 4))
    print("-" * 40)

best_name = max(
    results,
    key=lambda name: results[name]["Macro F1"]
)

print("\nBEST MODEL:", best_name)

# Refit vectorizer using all official training data
final_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=10000,
    min_df=2,
    sublinear_tf=True
)

X_full = final_vectorizer.fit_transform(X)

# Train selected model on all training data
if best_name == "Naive Bayes":
    best_model = MultinomialNB()
elif best_name == "Logistic Regression":
    best_model = LogisticRegression(max_iter=1000)
else:
    best_model = CalibratedClassifierCV(
        LinearSVC(max_iter=5000),
        cv=3
    )

best_model.fit(X_full, y)

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(final_vectorizer, "models/tfidf_vectorizer.pkl")

pd.DataFrame(results).T.to_csv(
    "reports/model_comparison.csv"
)

print("\nBest model saved successfully!")
print("Calibrated confidence scores are now available.")
