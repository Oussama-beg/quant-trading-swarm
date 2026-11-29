


import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load dataset
df = pd.read_csv(
    "data/all-data.csv",
    encoding="latin1",
    header=None,
    names=["sentiment", "news"]
)

# Preserve important negation words
negations = {"no", "not", "nor", "never"}
stop_words = set(ENGLISH_STOP_WORDS) - negations

# Text cleaning function
def clean_text(text):
    text = text.lower()

    # Remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    words = text.split()

    # Remove stop words
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# Apply cleaning
df["clean_news"] = df["news"].apply(clean_text)

# Display original and cleaned articles
print("===== ORIGINAL NEWS =====")
print(df["news"].head())

print("\n===== CLEANED NEWS =====")
print(df["clean_news"].head())

# Save cleaned dataset
df.to_csv("data/cleaned_news.csv", index=False)

print("\nCleaned dataset saved successfully!")
