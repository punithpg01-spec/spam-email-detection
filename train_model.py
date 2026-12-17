
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("emails.csv")

# Separate messages and categories
X = df["Message"]
y = df["Category"]

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train the model
model = ComplementNB()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Test with a custom email
test_email = ["Congratulations! You have won a free prize. Click here to claim your reward now!"]

test_vector = vectorizer.transform(test_email)

test_prediction = model.predict(test_vector)

print("Custom email prediction:", test_prediction[0])

# Test a legitimate email
normal_email = ["Can we meet tomorrow to discuss the project?"]

normal_vector = vectorizer.transform(normal_email)
normal_prediction = model.predict(normal_vector)

print("Normal email prediction:", normal_prediction[0])

# Test multiple messages
test_messages = [
    "Congratulations! You won a free lottery prize. Claim now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! You have won cash. Call now to claim your reward!",
    "Please send me the project report by tomorrow.",
    "Get a free entry in our weekly competition. Text WIN now."
]

print("\n===== MULTIPLE EMAIL TESTS =====")

for message in test_messages:
    message_vector = vectorizer.transform([message])
    prediction = model.predict(message_vector)[0]

    print("Email:", message)
    print("Prediction:", prediction)
    print("-----------------------------")


# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="spam", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="spam", zero_division=0)

print("\n===== MODEL EVALUATION =====")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model and vectorizer
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

# Test with a new email
new_email = ["Can we meet tomorrow to discuss the project?"]

email_vectorized = vectorizer.transform(new_email)
prediction = model.predict(email_vectorized)

print("\nEmail:", new_email[0])
print("Prediction:", prediction[0])
