import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import joblib
import os

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Text preprocessing
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove special chars
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize
    words = text.split()
    # Remove stopwords and lemmatize
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(words)

# Check for dataset files
def load_dataset():
    datasets = {
        'true': ['True.csv', 'true_news.csv', 'real_news.csv'],
        'fake': ['Fake.csv', 'fake_news.csv']
    }
    
    for true_file in datasets['true']:
        if os.path.exists(true_file):
            for fake_file in datasets['fake']:
                if os.path.exists(fake_file):
                    true_news = pd.read_csv(true_file)
                    fake_news = pd.read_csv(fake_file)
                    true_news['label'] = 0  # 0 for real news
                    fake_news['label'] = 1  # 1 for fake news
                    return pd.concat([true_news, fake_news])
    
    # Fallback to sample data if no files found
    print("No dataset files found. Using sample data.")
    data = {
        'text': [
            'Scientists confirm climate change is real threat',
            'Aliens landed in New York yesterday says government insider',
            'New study shows benefits of regular exercise',
            'Drinking bleach cures COVID-19 according to secret documents',
            'Parliament passes new education reform bill',
            'Celebrity claims moon landing was faked in recent interview'
        ],
        'label': [0, 1, 0, 1, 0, 1]
    }
    return pd.DataFrame(data)

# Main training function
def train_and_save_model():
    dataset = load_dataset()
    dataset['text'] = dataset['title'] + ' ' + dataset['text'] if 'title' in dataset.columns else dataset['text']
    dataset['cleaned_text'] = dataset['text'].apply(preprocess_text)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        dataset['cleaned_text'], dataset['label'], test_size=0.2, random_state=42
    )

    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model trained with accuracy: {accuracy*100:.2f}%")

    # Save model
    joblib.dump(model, 'fake_news_model.joblib')
    joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')
    print("Model saved to 'fake_news_model.joblib'")

if __name__ == '__main__':
    train_and_save_model()
