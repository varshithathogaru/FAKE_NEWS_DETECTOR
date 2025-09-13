# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
import pickle

# Load dataset
true = pd.read_csv("data/true.csv")
fake = pd.read_csv("data/fake.csv")

# Add labels
true["label"] = 1   # Real
fake["label"] = 0   # Fake

# Combine
data = pd.concat([true, fake], axis=0)
data = data.sample(frac=1).reset_index(drop=True)

X = data["title"]  # or you can use "text"
y = data["label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorize
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train_vec, y_train)

# Accuracy
score = model.score(X_test_vec, y_test)
print(f"Model Accuracy: {round(score*100, 2)}%")

# Save model & vectorizer
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/vector.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
