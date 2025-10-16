# src/train.py

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer
import nltk

# Download necessary NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """Clean, tokenize, and lemmatize text"""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)            # remove HTML tags
    text = re.sub(r'http\S+|www.\S+', ' ', text)  # remove URLs
    text = re.sub(r'[^a-z0-9\s]', ' ', text)      # remove punctuation

    tokenizer = TreebankWordTokenizer()
    tokens = tokenizer.tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop and len(t) > 1]
    return " ".join(tokens)

def main():
    # Load CSV (correct file name)
    df = pd.read_csv("data/product_reviews.csv", names=['review','label'], header=0)
    print(f"✅ Loaded {len(df)} rows of data")

    # Use only 5000 rows for faster training
    df = df.head(5000)
    print(f"⚡ Using subset: {len(df)} rows for training")

    # Clean text
    df['clean'] = df['review'].apply(clean_text)

    X = df['clean']
    y = df['label']

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Pipeline and model
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression(max_iter=1000, solver='liblinear'))
    ])

    param_grid = {
        'tfidf__ngram_range': [(1,1), (1,2)],
        'clf__C': [0.1, 1, 10],
    }

    grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)

    print("✅ Best Params:", grid.best_params_)
    y_pred = grid.predict(X_val)
    print(classification_report(y_val, y_pred))
    print("ROC AUC:", roc_auc_score(y_val, grid.predict_proba(X_val)[:,1]))

    # Save model
    joblib.dump(grid.best_estimator_, 'models/sentiment_lr.pkl')
    print("💾 Model saved at models/sentiment_lr.pkl")

if __name__ == "__main__":
    main()
