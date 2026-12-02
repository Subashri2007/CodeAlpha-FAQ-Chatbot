import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Smart FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e0f2fe, #ede9fe);
}
.main-title {
    text-align: center;
    color: #312e81;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #475569;
    font-size: 16px;
}
.stButton > button {
    background: #4f46e5;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    padding: 10px;
}
.stButton > button:hover {
    background: #3730a3;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🤖 Smart FAQ Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your smart assistant for college-related questions</div>',
    unsafe_allow_html=True
)

st.divider()

faqs = {
    "What is the college name?":
        "The college name is Sri Sairam Engineering College.",

    "Where is the college located?":
        "The college is located in Chennai, Tamil Nadu.",

    "What courses are available?":
        "The college offers various Engineering and Technology courses.",

    "What is the library timing?":
        "The library is generally open during college working hours.",

    "How can I contact the college?":
        "You can contact the college through its official website.",

    "What is the admission process?":
        "You can check the official college website for admission details.",

    "Does the college have sports facilities?":
        "Yes, the college provides sports and extracurricular facilities.",

    "What is the college working time?":
        "College working hours may vary. Please check the official timetable."
}

questions = list(faqs.keys())
answers = list(faqs.values())

st.subheader("💬 Ask Your Question")

user_question = st.text_input(
    "Enter your question:",
    placeholder="Type your question here..."
)

if st.button("Find Answer 🔍"):

    if user_question.strip():

        vectorizer = TfidfVectorizer()
        all_questions = questions + [user_question]

        tfidf_matrix = vectorizer.fit_transform(all_questions)

        similarity = cosine_similarity(
            tfidf_matrix[-1],
            tfidf_matrix[:-1]
        )

        best_match = similarity.argmax()
        score = similarity[0][best_match]

        if score >= 0.15:
            st.success("✅ Answer Found!")
            st.info(answers[best_match])
        else:
            st.warning(
                "Sorry, I don't know the answer. "
                "Please try another question."
            )

    else:
        st.warning("Please enter a question.")

st.divider()

st.markdown(
    "<center>✨ Developed using Python, Streamlit and NLP</center>",
    unsafe_allow_html=True
)

st.markdown(
    "<center>CodeAlpha AI Internship</center>",
    unsafe_allow_html=True
)