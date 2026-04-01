import streamlit as st
import pickle
import nltk


# Load the model and vectorizer
tfidf=pickle.load(open("vectorizer.pkl","rb"))
model=pickle.load(open("model.pkl","rb"))

import string
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()
def transform_text(text):
    from nltk.corpus import stopwords
    stop_words = stopwords.words("english")

    text = text.lower()  # for lower case
    text = nltk.word_tokenize(text)  # for tokenization
    y = []
    for i in text:
        if i.isalnum():  # this will only keep the alphanumeric characters (removes special char)
            y.append(i)
    text = y.copy()
    y.clear()
    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)
    text=y[:]
    y.clear()
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

st.title("SMS/Email Spam Classifier")
# Get user input
input_sms=st.text_input("Enter your message here:")

if st.button("Predict"):
    # her we have to do the following steps:
    # 1.preprocess 
    # 2.vectorize
    # 3.predict
    # 4.display the result

    transform_sms=transform_text(input_sms)
    vector_input=tfidf.transform([transform_sms])
    result=model.predict(vector_input)[0]
    if result==1:
        st.header("this is a spam message")
    else:
        st.header("this is not a spam message")    

    



