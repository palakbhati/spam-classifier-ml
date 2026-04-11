import streamlit as st
import pickle
import string
import os
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk
import ssl

# --------------------------
# Fix SSL (for Render)
# --------------------------
try:
    _create_unverified_https_context = ssl._create_unverified_context
    ssl._create_default_https_context = _create_unverified_https_context
except:
    pass

# Download only stopwords (lightweight)
nltk.download('stopwords')

# --------------------------
# Text preprocessing
# --------------------------
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()

    # ✅ Use simple split instead of nltk tokenizer (IMPORTANT FIX)
    words = text.split()

    # Remove non-alphanumeric
    words = [i for i in words if i.isalnum()]

    # Remove stopwords & punctuation
    words = [i for i in words if i not in stop_words and i not in string.punctuation]

    # Stemming
    words = [ps.stem(i) for i in words]

    return " ".join(words)

# --------------------------
# Load model and vectorizer
# --------------------------
@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    vectorizer_path = os.path.join(current_dir, "vectorizer.pkl")
    model_path = os.path.join(current_dir, "model.pkl")

    with open(vectorizer_path, 'rb') as f:
        tfidf = pickle.load(f)

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    return tfidf, model

tfidf, model = load_model()

# --------------------------
# Streamlit UI
# --------------------------
st.title("📧 Email / SMS Spam Classifier")

input_sms = st.text_area("Enter the message:")

if st.button("Predict"):
    if input_sms.strip() == "":
        st.warning("Please enter a message!")
    else:
        try:
            # Preprocess
            transformed_sms = transform_text(input_sms)

            # Vectorize
            vector_input = tfidf.transform([transformed_sms]).toarray()

            # Predict
            result = model.predict(vector_input)[0]

            # Display result
            if result == 1:
                st.error("🚨 Spam Message Detected!")
            else:
                st.success("✔ This is a Safe Message.")

        except Exception as e:
            st.error(f"Error: {e}")