# MailGuard – Spam Email Detection

## Project Overview
MailGuard is a Machine Learning-based web application that classifies messages as Spam or Ham (Not Spam).

## Features
- Detects spam and legitimate messages.
- Uses Natural Language Processing (NLP).
- TF-IDF text vectorization.
- Complement Naive Bayes classification.
- Dark-themed professional user interface.
- Real-time message prediction.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF
- Complement Naive Bayes
- HTML, CSS, JavaScript
- GitHub Pages

## Dataset
- SMS Spam Collection dataset.
- Total messages: 5,572.
- Ham messages: 4,825.
- Spam messages: 747.

## Model Performance
- Accuracy: 96.95%
- Spam Precision: 86.16%
- Spam Recall: 91.95%
- Spam F1-score: 88.96%

## Project Files
- `index.html` – Web application interface.
- `model_data.json` – Exported machine learning model data.
- `train_model.py` – Model training and evaluation.
- `export_model.py` – Exports the trained model.
- `app.py` – Original Streamlit application.
- `emails.csv` – Processed dataset.
- `convert_dataset.py` – Dataset conversion script.

## Live Demo
https://punithpg01-spec.github.io/spam-email-detection/

## How It Works
1. User enters a message.
2. Text is converted into numerical features using TF-IDF.
3. Complement Naive Bayes classifies the message.
4. The application displays Spam or Ham.

## Author
Machine Learning Project