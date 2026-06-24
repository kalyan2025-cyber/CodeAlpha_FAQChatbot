import streamlit as st
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQ data
with open("faq.json", "r") as file:
    faq_data = json.load(file)

questions = list(faq_data.keys())
answers = list(faq_data.values())

# Page Config
st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖"
)

st.title("🤖 FAQ Chatbot")
st.write("Ask a question related to AI, Python, Machine Learning, etc.")

user_question = st.text_input("Enter your question")

if st.button("Get Answer"):

    if user_question.strip():

        vectorizer = TfidfVectorizer()

        vectors = vectorizer.fit_transform(
            questions + [user_question]
        )

        similarity = cosine_similarity(
            vectors[-1],
            vectors[:-1]
        )

        best_match = similarity.argmax()

        st.success(answers[best_match])

    else:
        st.warning("Please enter a question.")