from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
from .preprocess import clean_text

app = FastAPI(title="Sentiment Analysis Web App")

# Load model
model = joblib.load("models/sentiment_lr.pkl")

# Set up templates folder
templates = Jinja2Templates(directory="src/templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None})

@app.post("/", response_class=HTMLResponse)
def predict(request: Request, review: str = Form(...)):
    cleaned = clean_text(review)
    prob = model.predict_proba([cleaned])[0][1]
    label = int(model.predict([cleaned])[0])
    sentiment = "Positive" if label == 1 else "Negative"
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": {"review": review, "sentiment": sentiment, "probability": f"{prob:.2f}"}}
    )
