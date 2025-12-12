## Developing end to end Streamlit application for Sentiment analysis using Simple RNN 
# required libraries

# Step-1 : Import Libraries and load the model
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential,load_model
from tensorflow.keras.layers import Embedding
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.preprocessing import sequence
import numpy as np
from tensorflow.keras.preprocessing.text import one_hot

#Step-2 : Load the IMDB dataset word index
word_index=imdb.get_word_index()
reverse_word_index={ value : key for key,value in word_index.items()}

# step-3 : Load the pre trained model with ReLU activation
model=load_model('simple_rnn_imdb.keras')

## step-4 Function to preprocess user input 
def preprocess_text(text):
    words=text.lower().split()
    encoded_review=[word_index.get(word,2)+3 for word in words]
    padded_review=sequence.pad_sequences([encoded_review],maxlen=500)
    return padded_review

## step-5   Function to decode the review
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i) for i in encoded_review])

## step-6 Function to predict the sentiment
def predict_sentiment(review):
    preprocessed_input=preprocess_text(review)
    prediction=model.predict(preprocessed_input)
    sentiment='Positive' if prediction[0][0] else 'Negative'
    return sentiment,prediction[0][0]


import streamlit as st
## Streamlit app
st.title('IDMB Movie Review Sentiment Analysis')
st.write('Enter a movie review to clssify it as positive or negative.')

# user input
user_input=st.text_area('Movie_Review')

if st.button('Classify'):
    preprocessed_input=preprocess_text(user_input)

    #make prediction
    prediction=model.predict(preprocessed_input)
    sentiment='Positive' if prediction[0][0] >0.5 else 'Negative'

    #Display the result
    st.write(f'Sentiment :{sentiment}')
    st.write(f'Prediction score: {prediction[0][0]}')
else:
    st.write('Please enter a movie review.')    