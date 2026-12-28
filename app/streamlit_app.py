
import streamlit as st
import pandas as pd
import joblib
import re
import numpy as np
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI-Powered Customer Support Classifier",
    page_icon="🤖",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent


# ==================================================
# BANKING77 INTENT NAMES
# ==================================================

INTENT_NAMES = [
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "cash_withdrawal_pending",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate",
    "cash_withdrawal_wrong_exchange_rate"
]


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FA;
    color: #101E35;
}

h1, h2, h3 {
    color: #101E35 !important;
    font-weight: 750 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #101E35 !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 10px !important;
    font-size: 16px !important;
}

/* CLASSIFY BUTTON */

div.stButton > button {
    background-color: #B91C1C !important;
    color: #FFFFFF !important;
    border: 2px solid #B91C1C !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
    font-size: 16px !important;
    padding: 10px 24px !important;
    min-height: 45px !important;
    opacity: 1 !important;
}

div.stButton > button p,
div.stButton > button span {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

div.stButton > button:hover {
    background-color: #991B1B !important;
    border-color: #991B1B !important;
    color: #FFFFFF !important;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

section[data-testid="stSidebar"] {
    background-color: #101E35;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.stDownloadButton button {
    background-color: #087F83 !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    font-weight: bold !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD MODEL AND VECTORIZER
# ==================================================

@st.cache_resource
def load_model():

    model_path = BASE_DIR / "models" / "best_model.pkl"

    vectorizer_path = (
        BASE_DIR / "models" / "tfidf_vectorizer.pkl"
    )

    model = joblib.load(model_path)

    vectorizer = joblib.load(vectorizer_path)

    return model, vectorizer


model, vectorizer = load_model()


# ==================================================
# TEXT PREPROCESSING
# ==================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==================================================
# PROJECT HEADER
# ==================================================

st.title("AI-Powered Customer Support Classifier")

st.markdown(
    "**Advanced Machine Learning Based Banking NLP System**"
)

st.markdown("---")


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("Project Information")

st.sidebar.markdown("""
### About Project

This system uses Natural Language Processing
and Machine Learning to classify banking
customer support messages.

### Technologies

- Python
- Natural Language Processing
- TF-IDF
- Machine Learning
- Linear SVM
- Streamlit

### Dataset

Banking77 Dataset

### Intent Classes

77 Banking Intents
""")


# ==================================================
# CUSTOMER MESSAGE INPUT
# ==================================================

st.subheader("Customer Support Message")

st.write(
    "Enter a banking customer message below "
    "to predict its intent."
)

customer_message = st.text_area(
    "Customer Message",
    placeholder="Example: I have not received my bank card yet.",
    height=130
)

classify_button = st.button(
    "Classify Message",
    type="primary",
    use_container_width=True
)


# ==================================================
# PREDICTION
# ==================================================

if classify_button:

    if customer_message.strip():

        cleaned_message = clean_text(customer_message)

        transformed_message = vectorizer.transform(
            [cleaned_message]
        )

        prediction = model.predict(
            transformed_message
        )[0]

        intent_id = int(prediction)

        st.markdown("---")

        st.subheader("Prediction Results")

        # Actual intent name
        if 0 <= intent_id < len(INTENT_NAMES):

            intent_name = INTENT_NAMES[intent_id]

            display_name = (
                intent_name
                .replace("_", " ")
                .replace("?", "")
                .title()
            )

        else:

            display_name = "Unknown Intent"

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Intent",
                display_name
            )

        with col2:

            st.metric(
                "Intent ID",
                str(intent_id)
            )

        st.success(
            f"Customer Intent Identified: {display_name}"
        )

        # Confidence score
        confidence = None

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                transformed_message
            )[0]

            confidence = float(
                np.max(probabilities)
            ) * 100

        if confidence is not None:

            st.subheader("Prediction Confidence")

            st.progress(
                min(int(confidence), 100)
            )

            st.write(
                f"Estimated confidence: **{confidence:.2f}%**"
            )

            if confidence >= 60:

                st.success(
                    "Relatively strong prediction. "
                    "Verify when needed."
                )

            else:

                st.warning(
                    "Low confidence. Human review is recommended."
                )

        else:

            st.info(
                "Prediction completed. "
                "A probability-based confidence score "
                "is not available."
            )

    else:

        st.warning(
            "Please enter a customer message first."
        )


# ==================================================
# MODEL PERFORMANCE DASHBOARD
# ==================================================

st.markdown("---")

st.header("Model Performance Dashboard")

comparison_path = (
    BASE_DIR / "reports" / "model_comparison.csv"
)

if comparison_path.exists():

    comparison_df = pd.read_csv(comparison_path)

    st.subheader("Model Comparison")

    st.dataframe(
        comparison_df,
        use_container_width=True
    )

else:

    st.info("Model comparison report is not available.")


# ==================================================
# CLASSIFICATION REPORT
# ==================================================

st.markdown("---")

st.subheader("Classification Report")

report_path = (
    BASE_DIR / "reports" / "classification_report.csv"
)

if report_path.exists():

    report_df = pd.read_csv(report_path)

    st.dataframe(
        report_df,
        use_container_width=True
    )

else:

    st.info("Classification report is not available.")


# ==================================================
# CONFUSION MATRIX
# ==================================================

st.markdown("---")

st.subheader("Confusion Matrix")

confusion_path = (
    BASE_DIR / "reports" / "confusion_matrix.png"
)

if confusion_path.exists():

    st.image(
        str(confusion_path),
        use_container_width=True
    )

else:

    st.info("Confusion matrix is not available.")


# ==================================================
# ERROR ANALYSIS
# ==================================================

st.markdown("---")

st.subheader("Error Analysis")

error_path = (
    BASE_DIR / "reports" / "misclassified_examples.csv"
)

if error_path.exists():

    error_df = pd.read_csv(error_path)

    st.write(
        "Examples where predicted intent did not "
        "match the actual intent."
    )

    st.dataframe(
        error_df.head(50),
        use_container_width=True
    )

    csv_data = error_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Error Analysis CSV",
        data=csv_data,
        file_name="misclassified_examples.csv",
        mime="text/csv"
    )

else:

    st.info("Error analysis report is not available.")


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p style="color:#087F83; font-weight:bold;">
        Advanced NLP Project | Banking77 Dataset |
        Machine Learning Based Customer Support System
    </p>
</div>
""", unsafe_allow_html=True)
