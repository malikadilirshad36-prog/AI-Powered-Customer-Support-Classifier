
import pandas as pd
import joblib

from sklearn.metrics import accuracy_score

print("Loading test dataset and trained model...")

# Load test data
test_df = pd.read_csv("data/processed/test_cleaned.csv")

# Load model and vectorizer
model = joblib.load("models/best_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Prepare test data
X_test = vectorizer.transform(test_df["clean_text"])
y_test = test_df["label"]

# Generate predictions
y_pred = model.predict(X_test)

# Add predictions to dataframe
results = test_df.copy()
results["predicted_label"] = y_pred
results["correct"] = results["label"] == results["predicted_label"]

# Select incorrect predictions
errors = results[results["correct"] == False].copy()

# Convert intent IDs into names
from datasets import load_dataset

dataset = load_dataset("PolyAI/banking77")
intent_names = dataset["train"].features["label"].names

errors["actual_intent"] = errors["label"].apply(
    lambda x: intent_names[int(x)]
)

errors["predicted_intent"] = errors["predicted_label"].apply(
    lambda x: intent_names[int(x)]
)

# Save results
errors.to_csv(
    "reports/misclassified_examples.csv",
    index=False
)

# Display summary
accuracy = accuracy_score(y_test, y_pred)

print("\n========== ERROR ANALYSIS ==========")
print("Total test messages:", len(test_df))
print("Correct predictions:", results["correct"].sum())
print("Incorrect predictions:", len(errors))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\nSample Incorrect Predictions:")
print(
    errors[
        ["text", "actual_intent", "predicted_intent"]
    ].head(10).to_string(index=False)
)

print("\nError Analysis Completed!")
print("Report saved: reports/misclassified_examples.csv")
