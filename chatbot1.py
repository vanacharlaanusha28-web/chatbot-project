import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Safe CSV loading (prevents errors)
df = pd.read_csv("qa.csv", encoding="utf-8")

questions = df["question"].astype(str)
answers = df["answer"].astype(str)

# Convert text into vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

# UI
st.title("🤖 Retrieval Chatbot")
st.write("Ask me anything from my dataset")

user_input = st.text_input("Enter your question:")

if user_input:
    input_vec = vectorizer.transform([user_input])

    similarity = cosine_similarity(input_vec, X)

    index = similarity.argmax()
    score = similarity[0][index]

    # fallback for unknown questions
    if score < 0.2:
        st.warning("🤖 Sorry, I don't know the answer to that.")
    else:
        st.success(answers.iloc[index])