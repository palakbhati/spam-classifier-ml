import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import os

# --------------------------
# Setup NLTK for Render
# --------------------------
# Create a local nltk_data folder
nltk_data_dir = os.path.join(os.path.dirname(__file__), "nltk_data")
os.makedirs(nltk_data_dir, exist_ok=True)

# Tell NLTK to look here
nltk.data.path.append(nltk_data_dir)

# Download required resources if not present
for resource in ['punkt', 'stopwords']:
    try:
        nltk.data.find(f'tokenizers/{resource}' if resource=='punkt' else f'corpora/{resource}')
    except LookupError:
        nltk.download(resource, download_dir=nltk_data_dir)

# --------------------------
# Text preprocessing
# --------------------------
ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)  # Correct 'punkt' used here

    # Remove non-alphanumeric
    y = [i for i in text if i.isalnum()]

    # Remove stopwords & punctuation
    y = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]

    # Stemming
    y = [ps.stem(i) for i in y]

    return " ".join(y)

# --------------------------
# Load model and vectorizer
# --------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
vectorizer_path = os.path.join(current_dir, "vectorizer.pkl")
model_path = os.path.join(current_dir, "model.pkl")

with open(vectorizer_path, 'rb') as f:
    tfidf = pickle.load(f)

with open(model_path, 'rb') as f:
    model = pickle.load(f)

# --------------------------
# Streamlit UI
# --------------------------
st.title("📧 Email / SMS Spam Classifier")

input_sms = st.text_area("Enter the message:")

if st.button("Predict"):
    if input_sms.strip() == "":
        st.warning("Please enter a message!")
    else:
        # 1. Preprocess
        transformed_sms = transform_text(input_sms)
        # 2. Vectorize
        vector_input = tfidf.transform([transformed_sms]).toarray()
        # 3. Predict
        result = model.predict(vector_input)[0]
        # 4. Display result
        if result == 1:
            st.error("🚨 Spam Message Detected!")
        else:
            st.success("✔ This is a Safe Message.")
