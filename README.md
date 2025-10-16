# 🛍️ Product Review Sentiment Analysis (Logistic Regression)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API%20Development-brightgreen)](https://fastapi.tiangolo.com/)
[![ML](https://img.shields.io/badge/ML-Logistic%20Regression-yellow)]()
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## 📚 Table of Contents
- [Overview](#overview)  
- [Features](#features)  
- [Tech Stack](#tech-stack)  
- [Project Structure](#project-structure)  
- [Getting Started](#getting-started)  
  - [Prerequisites](#prerequisites)  
  - [Installation](#installation)  
  - [Run Training](#run-training)  
  - [Run Visualizations](#run-visualizations)  
  - [Run App](#run-app)  
- [Usage Examples](#usage-examples)  
- [Visualizations & Outputs](#visualizations--outputs)  
- [Model Performance (Example)](#model-performance-example)  
- [Future Improvements](#future-improvements)  
- [Author](#author)  
- [License](#license)

---

## 🧠 Overview
This repository contains a complete pipeline for **binary sentiment classification** of product reviews — identifying whether feedback is **positive** or **negative**.  

It includes:
- Text preprocessing  
- Model training using **Logistic Regression**  
- Data visualization (Box Plot, Decision Tree, Confusion Matrix)  
- Deployment via **FastAPI** for real-time predictions

---

## 🌟 Features
- Text preprocessing (tokenization, stopword removal, lemmatization)  
- TF-IDF vectorization  
- Logistic Regression training & evaluation  
- Model saving and re-use (`models/sentiment_lr.pkl`)  
- Data visualizations using Seaborn & Matplotlib  
- Web UI and API for live testing via FastAPI  

---

## 🧰 Tech Stack
| Category | Tools |
|-----------|--------|
| **Language** | Python 3.10+ |
| **Libraries** | pandas, numpy, scikit-learn, nltk, matplotlib, seaborn, joblib |
| **Framework** | FastAPI, Uvicorn |
| **Environment** | Virtual Environment (venv) |

---

## 🗂️ Project Structure
product-sentiment/
├── data/
│ ├── product_reviews.csv
│ └── prepare_data.py
│
├── models/
│ └── sentiment_lr.pkl
│
├── src/
│ ├── app.py # FastAPI app (web + API)
│ ├── train.py # Training script
│ ├── preprocess.py # Text cleaning utilities
│ ├── predict.py # Simple predict helper
│ ├── visualize.py # Data visualization
│ └── templates/
│ └── index.html # Web UI
│
├── notebook/
│ └── EDA.ipynb
│
├── README.md
└── requirements.txt


---

## ⚙️ Getting Started

### 
- (Optional) Install **Git**
- Create a **virtual environment** (recommended)

---

### 🧩 Installation
Run the following commands in your terminal:

# Create and activate virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# If requirements.txt is missing, install manually:
pip install pandas scikit-learn nltk matplotlib seaborn joblib fastapi uvicorn python-multipart

# Also, download NLTK resources once:
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

🧠 Run Training
# Train the model and save it to models/sentiment_lr.pkl:
python src/train.py

The default script trains on a sample dataset (e.g., 5,000 rows).
You can modify train.py to use the full dataset.

📊 Run Visualizations
# For visualizing data

Generate and save:
Box Plot
Decision Tree
Confusion Matrix

python src/visualize.py

Output images will appear in your plots/ or main project folder

🚀 Run App (FastAPI Web App)
# Launch your web interface on port 8000:
uvicorn src.app:app --reload --port 8000

Then open in browser:
Web UI → http://127.0.0.1:8000/
API Docs (Swagger) → http://127.0.0.1:8000/docs

💬 Usage Examples
Example Input:
"The product quality is amazing and delivery was super fast!"
Example Output :
{
  "label": 1,
  "sentiment": "Positive",
  "probability_positive": 0.92
}

🎯 Model Performance (Example)
| Metric    | Score |
| --------- | ----- |
| Accuracy  | 84%   |
| Precision | 83%   |
| Recall    | 81%   |
| F1-Score  | 82%   |
Performance may vary based on dataset size and preprocessing settings.

🔮 Future Improvements

Integrate BERT or LSTM for improved accuracy

Add cross-validation and hyperparameter tuning

Create an interactive dashboard for analytics

Support multi-language sentiment detection

Host the app on Render or Hugging Face Spaces

👩‍💻 Author

Ankeeta Mahajan
🎓 B.Tech CSE | Aspiring Data Scientist & ML Engineer
🌐 Instagram: @ankeeta.mahajan
💼 LinkedIn: www.linkedin.com/in/ankeeta-mahajan-b295182a7
📧 Email: ankeetamahajan151@example.com

📝 License
This project is licensed under the MIT License — feel free to use, modify, and share.

⭐ If you liked this project, please give it a star on GitHub! 🌟

---


