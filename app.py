import streamlit as st
import joblib
import string
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ------------------ Page Config ------------------
st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="centered"
)

# ------------------ Load Model ------------------
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
emotion_map = joblib.load("emotion_number.pkl")

reverse_map = {v: k for k, v in emotion_map.items()}

stop_words = ENGLISH_STOP_WORDS

# ------------------ CSS ------------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#6C63FF,#4FACFE);
}

.main{
    background:white;
    padding:30px;
    border-radius:20px;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#1E3A8A;
}

.subtitle{
    text-align:center;
    color:black;
    font-size:18px;
}

.result{
    text-align:center;
    padding:20px;
    border-radius:15px;
    background:#F4F4F4;
    margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

# ------------------ Sidebar ------------------

st.sidebar.title("😊 Emotion Detection")

st.sidebar.info("""
### Model

✔ Logistic Regression

✔ TF-IDF Vectorizer

✔ NLP Preprocessing
""")

st.sidebar.markdown("---")

st.sidebar.success("Developed by Kaushal Sharma")

# ------------------ Preprocessing ------------------

def preprocess(text):

    text = text.lower()

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    text = ''.join(i for i in text if not i.isdigit())

    text = ''.join(i for i in text if i.isascii())

    words = [
        w for w in text.split()
        if w not in stop_words
    ]

    return " ".join(words)

# ------------------ Emojis ------------------

emoji = {
    "joy":"😊",
    "sadness":"😢",
    "anger":"😡",
    "fear":"😨",
    "love":"❤️",
    "surprise":"😲"
}

# ------------------ Main UI ------------------

st.markdown(
    "<h1 class='title'>😊 Emotion Detection</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>Detect emotions from text using Machine Learning/NLP</p>",
    unsafe_allow_html=True
)

text = st.text_area(
    "Enter Your Text",
    height=180,
    placeholder="Example: I am feeling very happy today!"
)

col1,col2 = st.columns(2)

predict = col1.button("🔍 Predict")

clear = col2.button("🗑 Clear")

if clear:
    st.rerun()

if predict:

    if text.strip()=="":

        st.warning("Please enter some text.")

    else:

        clean_text = preprocess(text)

        vector = vectorizer.transform([clean_text])

        prediction = model.predict(vector)[0]

        emotion = reverse_map[prediction]

        st.markdown("---")

        st.success(
            f"{emoji.get(emotion,'🙂')} **Predicted Emotion:** {emotion.title()}"
        )

        if hasattr(model,"predict_proba"):

            st.subheader("Prediction Confidence")

            probabilities = model.predict_proba(vector)[0]

            for i,p in enumerate(probabilities):

                st.write(
                    f"**{reverse_map[i].title()}**"
                )

                st.progress(float(p))

                st.write(
                    f"{p*100:.2f}%"
                )

        st.balloons()

st.markdown("---")

st.caption(
    "© 2026 Emotion Detection using NLP | Kaushal Sharma"
)
