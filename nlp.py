import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import joblib


df = pd.read_csv('./train.txt',sep=';',header=None,names=['text','emotion'])
# print(df)
# print(df.isnull().sum())
unique_emotion = df['emotion'].unique()

emotion_numbers ={}
i = 0
for emo in unique_emotion:
    emotion_numbers[emo] = i
    i+=1

df['emotion'] = df['emotion'].map(emotion_numbers)
# print(df.head())

df['text'] = df['text'].apply(lambda x: x.lower())
# print(df)

# remove .,;'!@#$%^&* this all :-----------------------------------------------------------------


def remove_punc(text):
    return text.translate(str.maketrans('','',string.punctuation))

df['text'] = df['text'].apply(remove_punc)
# print(df)

#remove number from text --------------------------------------------------------------------


def remove_number(txt):
    new = ""
    for i in txt:
        if not i.isdigit():
            new = new + i
    return new

df['text'] = df['text'].apply(remove_number)


def remove_emojis(txt):
    new = ""
    for i in txt:
        if  i.isascii():
            new += i
    return new



df['text'] = df['text'].apply(remove_emojis)

# nltk.download('punkt') 
# nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# print(len(stop_words))

# print(df.loc[2]['text'])

def remove(txt):
    word = txt.split()
    cleaned = []

    for i in word:
        if not i in stop_words:
            cleaned.append(i)
    
    return ' '.join(cleaned)
df['text'] = df['text'].apply(remove)

# print(df.loc[1]['text'])


x_train,x_test,y_train,y_test = train_test_split(df['text'],df['emotion'],test_size=0.20,random_state=42)
# print(df.shape)
# print(x_train)

bow_vectorizer = CountVectorizer()

x_train_bow = bow_vectorizer.fit_transform(x_train)
x_test_bow = bow_vectorizer.transform(x_test)

nb_model = MultinomialNB()
nb_model.fit(x_train_bow,y_train)

pred_bow = nb_model.predict(x_test_bow)
# print(accuracy_score(y_test,pred_bow))
# print(pred_bow)
# print(y_test)


tfidf_vectorizer = TfidfVectorizer()
x_train_tfidf = tfidf_vectorizer.fit_transform(x_train)
x_test_tfidf = tfidf_vectorizer.transform(x_test)

nb2_model = MultinomialNB()
nb2_model.fit(x_train_tfidf,y_train)

y_pred = nb2_model.predict(x_test_tfidf)

# print(accuracy_score(y_test,y_pred))

logist_model = LogisticRegression(max_iter=1000)
logist_model.fit(x_train_tfidf,y_train)
log_pred = logist_model.predict(x_test_tfidf)
print(accuracy_score(y_test,log_pred))

joblib.dump(logist_model,'emotion_model.pkl')
joblib.dump(tfidf_vectorizer,'tfidf_vectorizer.pkl')
joblib.dump(emotion_numbers,'emotion_number.pkl')
print("model Saved Successfully")