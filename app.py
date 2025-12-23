from flask import Flask, render_template, request
import joblib
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import nltk

nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)
app.static_folder = 'static'

model = joblib.load('fake_news_model.joblib')
vectorizer = joblib.load('tfidf_vectorizer.joblib')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(words)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['news_text']
    cleaned_text = preprocess_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])
    prediction = model.predict(vectorized_text)
    confidence = np.max(model.predict_proba(vectorized_text)) * 100
    
    result = "⚠️ NAKLI NEWS DETECTED" if prediction[0] == 1 else "✅ AUTHENTIC NEWS"
    color = "#ff4d4d" if prediction[0] == 1 else "#4CAF50"
    
    return render_template('result.html', 
                         text=text, 
                         result=result,
                         confidence=f"{confidence:.1f}%",
                         color=color)

if __name__ == '__main__':
    app.run(debug=True)
