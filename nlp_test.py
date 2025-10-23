import nltk

#d stopwords 
#(nltk.download_shell())

#read the file and save it as a list clear
messages = [line.rstrip() for line in open('SMSSpamCollection')]

#print the rows of the list
print(len(messages))

#the 10 first messages
for mess_no,message in enumerate(messages[:10]):
    print(mess_no,message)
    print ('\n')

#read the file in correct form
import pandas as pd

messages = pd.read_csv('SMSSpamCollection', sep='\t', names=['label', 'message'])
print(messages.head())
#check for nan 
print(messages.info())
print("\n")
print(messages.describe())

#group by label
print(messages.groupby('label').describe())

#to see if the size of spam is bigger as a feature
import seaborn as sns
import matplotlib.pyplot as plt

messages['length'] = messages['message'].apply(len)
print(messages.head())

sns.histplot(data=messages, x='length', hue='label', bins=50)
plt.show()


#function for text processing
import string
from nltk.corpus import stopwords

def text_process(mess): 
    """ Takes in a string of text, then performs the following: 
    1. Remove all punctuation 
    2. Remove all stopwords 
    3. Returns a list of the cleaned text """ 
    
    # Check characters to see if they are in punctuation 
    nopunc = [char for char in mess if char not in string.punctuation] 
    
    # Join the characters again to form the string. 
    nopunc = ''.join(nopunc)
    
    # Now just remove any stopwords 
     
    return [word for word in nopunc.split() if word.lower() not in stopwords.words('english')]

print(messages['message'].head(5))
print("\nWith process\n")
print(messages['message'].head(5).apply(text_process))

#CountVectorizer to see how many words appear one time
from sklearn.feature_extraction.text import CountVectorizer

bow_transformer = CountVectorizer(analyzer=text_process).fit(messages['message'])
print(len(bow_transformer.vocabulary_))  


#use on dataset
messages_bow = bow_transformer.transform(messages['message'])
print('Shape of Sparse Matrix:', messages_bow.shape)
print('\nNumber of non-zero entries:', messages_bow.nnz)


#TF-IDF
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB

tfidf_transformer = TfidfTransformer().fit(messages_bow)
messages_tfidf = tfidf_transformer.transform(messages_bow)
print(messages_tfidf.shape)

#train test split 
from sklearn.model_selection import train_test_split

msg_train,msg_test,label_train,label_test=train_test_split(messages['message'],messages['label'],test_size=0.3)

from sklearn.pipeline import Pipeline

pipeline= Pipeline([
    ('bow',CountVectorizer(analyzer=text_process)),
    ("tfidf",TfidfTransformer()),
    ("classifier",MultinomialNB())

])
pipeline.fit(msg_train,label_train)
predictions=pipeline.predict(msg_test)

from sklearn.metrics import classification_report
print(classification_report(label_test,predictions))

pred = pipeline.predict(["WINNER! Call now to claim your prize"])
print(pred)
