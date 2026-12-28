
from datasets import load_dataset

print("Downloading Banking77 Dataset...")

# Load Banking77 dataset
dataset = load_dataset("PolyAI/banking77")

# Save training data
dataset["train"].to_csv("data/raw/train.csv", index=False)

# Save testing data
dataset["test"].to_csv("data/raw/test.csv", index=False)

print("\nDataset Downloaded Successfully!")

print("Training examples:", len(dataset["train"]))
print("Testing examples:", len(dataset["test"]))

print("\nDataset Columns:")
print(dataset["train"].column_names)

print("\nFirst Training Example:")
print(dataset["train"][0])
