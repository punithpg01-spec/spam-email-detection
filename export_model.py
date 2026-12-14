
import joblib
import json

# Load the trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Export the information needed by the website
model_data = {
    "vocabulary": vectorizer.vocabulary_,
    "idf": vectorizer.idf_.tolist(),
    "classes": model.classes_.tolist(),
    "class_log_prior": model.class_log_prior_.tolist(),
    "feature_log_prob": model.feature_log_prob_.tolist()
}

# Save everything in a JSON file
with open("model_data.json", "w") as file:
    json.dump(model_data, file)

print("Model exported successfully!")
print("Created model_data.json")
