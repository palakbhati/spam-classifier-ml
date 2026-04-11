import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import os
import ssl


try:
    _create_unverified_https_context = ssl._create_unverified_context
    ssl._create_default_https_context = _create_unverified_https_context
except:
    pass


nltk.download('punkt')
nltk.download('stopwords')


ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    # Remove non-alphanumeric
    y = [i for i in text if i.isalnum()]

    # Remove stopwords & punctuation
    y = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]

    # Stemming
    y = [ps.stem(i) for i in y]

    return " ".join(y)

# --------------------------
# Load model and vectorizer safely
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

        except Exception as e:
            st.error(f"Error: {e}")