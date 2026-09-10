import pickle as pkl
import streamlit as st
import nltk
import string
from nltk.corpus import stopwords

tfidf= pkl.load(open("vectorize.pkl","rb"))
model= pkl.load(open("model.pkl","rb"))

def transform_text(text):
    text=text.lower()                 #Converts to Lower
    text=nltk.word_tokenize(text)     #Converts into words

    x=[]
    for i in text:                   #Remove Special Chars
        if i.isalnum():
            x.append(i)
    text=x[:]
    x.clear()
    for i in text:                  #Remove Stopwords and Punctuations
        if i not in stopwords.words('english') and i not in string.punctuation:
            x.append(i)
    text=x[:]
    x.clear()
    from nltk.stem.porter import PorterStemmer
    ps = PorterStemmer()            #Stemming
    for i in text:
        x.append(ps.stem(i))

    return " ".join(x)


st.title("Email/SMS Spam Classifier")
input_sms=st.text_area("Input the Message")

if st.button("Predict"):
    #preproccess
    transformed_sms=transform_text(input_sms)
    #vectorize
    vector_input=tfidf.transform([transformed_sms])
    #Model
    result=model.predict(vector_input)[0]
    #Dsiplay
    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")