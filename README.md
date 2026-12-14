# MailGuard – Spam Email Detection

## Project Overview
MailGuard is a Machine Learning-based web application that identifies whether an email is Spam or Ham (Not Spam).

## Features
- Detects spam and legitimate emails.
- Uses Natural Language Processing (NLP).
- TF-IDF text vectorization.
- Multinomial Naive Bayes classification.
- Dark-themed user interface.
- Real-time email prediction.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- NLP
- TF-IDF
- Multinomial Naive Bayes
- HTML, CSS, JavaScript
- GitHub Pages

## Project Files
- `index.html` – Web application interface.
- `model_data.json` – Exported machine learning model data.
- `train_model.py` – Model training script.
- `export_model.py` – Model export script.
- `app.py` – Streamlit application.
- `emails.csv` – Training dataset.

## Live Demo
https://punithpg01-spec.github.io/spam-email-detection/

## How It Works
1. User enters an email message.
2. Text is converted into numerical features using TF-IDF.
3. The Naive Bayes model calculates the prediction.
4. The application displays Spam or Ham.

## Author
Machine Learning Project
