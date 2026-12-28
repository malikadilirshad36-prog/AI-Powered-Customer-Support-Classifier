
import joblib
import re

# Load trained model
model = joblib.load("models/best_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def predict_intent(message):

    # Clean user message
    cleaned_message = clean_text(message)

    # Convert message into TF-IDF features
    features = vectorizer.transform([cleaned_message])

    # Predict intent
    prediction = model.predict(features)[0]

    return prediction


if __name__ == "__main__":

    print("\nAI CUSTOMER SUPPORT INTENT CLASSIFIER")
    print("------------------------------------")

    message = input("Enter customer message: ")

    predicted_intent = predict_intent(message)

    print("\nCustomer Message:", message)
    print("Predicted Intent ID:", predicted_intent)
