import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample data
data = {
    "text": [
        "Win money now",
        "Limited offer click now",
        "Hi how are you",
        "Let's meet tomorrow",
        "Free lottery prize",
        "Hello friend"
    ],
    "label": [1, 1, 0, 0, 1, 0]  # 1 = spam, 0 = ham
}

df = pd.DataFrame(data)

# Vectorization
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model & vectorizer
pickle.dump(model, open("naive_bayes_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model saved successfully")
