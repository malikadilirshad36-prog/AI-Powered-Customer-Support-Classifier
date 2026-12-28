
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer


def extract_features():

    # Load cleaned training and testing data
    train_df = pd.read_csv("data/processed/train_cleaned.csv")
    test_df = pd.read_csv("data/processed/test_cleaned.csv")

    # Initialize TF-IDF
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        min_df=2,
        sublinear_tf=True
    )

    # Fit only on training data
    X_train = vectorizer.fit_transform(train_df["clean_text"])

    # Transform testing data without fitting
    X_test = vectorizer.transform(test_df["clean_text"])

    # Extract labels
    y_train = train_df["label"]
    y_test = test_df["label"]

    # Save vectorizer
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

    print("TF-IDF Feature Extraction Completed!")
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Number of features:", len(vectorizer.get_feature_names_out()))

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    extract_features()
