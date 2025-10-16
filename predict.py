# src/predict.py
import joblib
from preprocess import clean_text

model = joblib.load('models/sentiment_lr.pkl')

def predict(text):
    clean = clean_text(text)
    prob = model.predict_proba([clean])[0][1]
    label = int(model.predict([clean])[0])
    return {'label': label, 'probability_positive': float(prob)}

if __name__ == '__main__':
    example = "This product was amazing! I loved it so much."
    print(predict(example))
