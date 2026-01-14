import streamlit as st
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')




ps = PorterStemmer()
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

st.title("Email Spam Classifier")

input_sms = st.text_area("Enter the message")
    
#from the above logic this function is made to do text processing

def transform_text(text):
  #tokenizing
  text = text.lower()
  text = nltk.word_tokenize(text)

#only alphanumeric characters
  y = []
  for i in text:
    if i.isalnum():
      y.append(i)

#no stopword or punctuations in the sms
  text = y[:]
  y.clear()
  for i in  text:
    if i not in stopwords.words('english') and i not in string.punctuation:
      y.append(i)

#stemming the sms i.e loving ~ love
  text = y[:]
  y.clear()
  for i in  text:
      y.append(ps.stem(i))
  return " ".join(y) # Changed this line to join with spaces    


#spam or ham
if st.button("Predict"):
    #preprocessing
    transformed_sms = transform_text(input_sms)

#vectorization
    vector_input = tfidf.transform([transformed_sms])

#prediction
    result = model.predict(vector_input)[0]

    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")