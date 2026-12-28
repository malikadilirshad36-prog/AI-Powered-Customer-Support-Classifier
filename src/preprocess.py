
import re
import pandas as pd

def clean_text(text):
    """
    Clean customer support messages.
    """

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters but preserve letters and numbers
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset(input_path, output_path):

    # Load dataset
    df = pd.read_csv(input_path)

    # Check required column
    if "text" not in df.columns:
        raise ValueError("Dataset must contain a 'text' column")

    # Clean text
    df["clean_text"] = df["text"].apply(clean_text)

    # Save processed dataset
    df.to_csv(output_path, index=False)

    print("Preprocessing completed!")
    print("Total records:", len(df))
    print("\nSample cleaned messages:")
    print(df[["text", "clean_text"]].head())


if __name__ == "__main__":

    preprocess_dataset(
        "data/raw/train.csv",
        "data/processed/train_cleaned.csv"
    )

    preprocess_dataset(
        "data/raw/test.csv",
        "data/processed/test_cleaned.csv"
    )
