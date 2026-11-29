
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load cleaned dataset
df = pd.read_csv("data/cleaned_news.csv")

# Remove rows with missing or empty text
df = df.dropna(subset=["clean_news", "sentiment"])

df["clean_news"] = df["clean_news"].astype(str).str.strip()

df = df[df["clean_news"] != ""]

# Input text and target labels
X = df["clean_news"]
y = df["sentiment"]

print("Number of valid articles:", len(df))
print("Missing values:", df[["clean_news", "sentiment"]].isnull().sum().sum())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create TF-IDF + Naive Bayes pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("classifier", ComplementNB(alpha=0.5))
])

# Train the model
print("Training model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("\n===== MODEL RESULTS =====")

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["negative", "neutral", "positive"]
))

# Save trained model
joblib.dump(model, "models/news_sentiment_model.pkl")

print("\nModel saved successfully!")
