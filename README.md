# 📱 SMS Spam Detection

A simple NLP project that classifies text messages as **spam** or **ham** using:
- **NLTK** for text preprocessing (stopwords, punctuation removal)
- **TF-IDF** for feature extraction
- **Multinomial Naive Bayes** for classification

---

## 🚀 How it works
1. Load and explore the dataset (`SMSSpamCollection`)
2. Clean the text (remove punctuation & stopwords)
3. Convert messages into TF-IDF vectors
4. Train a Naive Bayes classifier
5. Evaluate with a pipeline (CountVectorizer → TF-IDF → MultinomialNB)

---

## 🧠 Model Accuracy
Achieves around **97–99% accuracy** on test data.

---


