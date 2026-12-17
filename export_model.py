
import joblib
import json

# Load trained Complement Naive Bayes model
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Export model data for JavaScript
model_data = {
    "vocabulary": vectorizer.vocabulary_,
    "idf": vectorizer.idf_.tolist(),
    "classes": model.classes_.tolist(),
    "class_log_prior": model.class_log_prior_.tolist(),
    "feature_log_prob": model.feature_log_prob_.tolist(),
    "model_type": "ComplementNB"
}

# Save JSON file
with open("model_data.json", "w") as file:
    json.dump(model_data, file)

print("Complement Naive Bayes model exported successfully!")
print("Created model_data.json")
