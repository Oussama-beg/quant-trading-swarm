
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


df = pd.read_csv("data/cleaned_news.csv")

df = df.dropna(subset=["clean_news", "sentiment"]).copy()
df["clean_news"] = df["clean_news"].astype(str).str.strip()
df = df[df["clean_news"] != ""].copy()


df = df.reset_index(drop=True)

label2id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

df["true_label"] = df["sentiment"].str.lower().map(label2id)
df = df.dropna(subset=["true_label"]).copy()
df["true_label"] = df["true_label"].astype(int)
df = df.reset_index(drop=True)


indices = list(range(len(df)))

_, test_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=df["true_label"]
)


y_test = df.loc[test_indices, "true_label"].tolist()


results = pd.read_csv("data/analyzed_news.csv")

if len(results) != len(df):
    raise ValueError(
        f"Dataset has {len(df)} rows but predictions have {len(results)} rows."
    )

y_pred = (
    results.loc[test_indices, ""]
    .str.lower()
    .map(label2id)
)

if y_pred.isna().any():
    raise ValueError("Some predictions are missing or invalid.")

y_pred = y_pred.astype(int).tolist()


print("\n========== DISTILBERT AGENT EVALUATION ==========")

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=["negative", "neutral", "positive"],
        zero_division=0
    )
)
predicted_sentiment
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))

print("\nEvaluation completed successfully!")

default 0; il vas mettre 0;
StopIteration in every single unhahced checkpoint manhattenn,game,scene,work,fire,house,special,unhanced,simple,tree,car,people,person,sheet,serface,base,size,height,label,player?