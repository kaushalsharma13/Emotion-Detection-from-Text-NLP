# 😊 Emotion Detection from Text using Machine Learning

An intelligent **Natural Language Processing (NLP)** application that predicts the emotion expressed in a piece of text using **Machine Learning**. The project uses **TF-IDF Vectorization** and **Logistic Regression** to classify text into multiple emotions, including **Joy, Sadness, Anger, Fear, Love,** and **Surprise**.

## 🚀 Features

- 📝 Detect emotions from user-entered text
- 🤖 Machine Learning-based prediction
- 🔤 Advanced text preprocessing (lowercasing, punctuation removal, stopword removal, etc.)
- 📊 TF-IDF Vectorization for feature extraction
- 😊 Emotion prediction with emoji support
- 📈 Prediction confidence scores
- 🎨 Modern and responsive Streamlit interface
- ⚡ Fast and real-time predictions
- ☁️ Ready for deployment on Streamlit Community Cloud

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- NLTK
- Joblib

## 🧠 Machine Learning Workflow

1. Data Collection
2. Text Preprocessing
3. TF-IDF Feature Extraction
4. Model Training (Logistic Regression)
5. Emotion Prediction
6. Streamlit Web Deployment

## 🎯 Supported Emotions

- 😊 Joy
- 😢 Sadness
- 😡 Anger
- 😨 Fear
- ❤️ Love
- 😲 Surprise

## 📂 Project Structure

```
Emotion-Detection/
│── app.py
│── train.py
│── emotion_model.pkl
│── tfidf_vectorizer.pkl
│── emotion_mapping.pkl
│── train.txt
│── requirements.txt
│── README.md
```

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📸 Project Preview

The application provides a clean and interactive user interface where users can enter text and instantly receive the predicted emotion along with confidence scores.

## 🌟 Future Improvements

- Deep Learning (LSTM/BiLSTM)
- BERT-based emotion classification
- Voice emotion detection
- Multilingual support
- Emotion history dashboard
- REST API integration

## 👨‍💻 Author

**Kaushal Sharma**

If you found this project useful, consider giving it a ⭐ on GitHub!
