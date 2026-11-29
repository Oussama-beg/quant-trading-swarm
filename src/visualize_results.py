
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create a folder for charts
os.makedirs("results", exist_ok=True)

# Load analyzed dataset
df = pd.read_csv("data/analyzed_news.csv")

sns.set_theme(style="whitegrid")


# 1. Sentiment distribution
plt.figure(figsize=(8, 5))

sentiment_counts = df["predicted_sentiment"].value_counts()

sns.barplot(
    x=sentiment_counts.index,
    y=sentiment_counts.values
)

plt.title("Distribution of Predicted News Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Number of Headlines")
plt.tight_layout()
plt.savefig("results/sentiment_distribution.png")
plt.show()


# 2. Model accuracy comparison
plt.figure(figsize=(8, 5))

models = ["ComplementNB", "DistilBERT"]
accuracies = [72.03, 81.11]

sns.barplot(x=models, y=accuracies)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(accuracies):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.savefig("results/model_comparison.png")
plt.show()


# 3. DistilBERT confusion matrix
confusion_matrix = [
    [100, 17, 4],
    [24, 493, 58],
    [16, 64, 193]
]

labels = ["Negative", "Neutral", "Positive"]

plt.figure(figsize=(7, 5))

sns.heatmap(
    confusion_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("DistilBERT Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("True Sentiment")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()


# 4. Precision, Recall and F1-score
metrics = pd.DataFrame({
    "Sentiment": ["Negative", "Neutral", "Positive"],
    "Precision": [0.71, 0.86, 0.76],
    "Recall": [0.83, 0.86, 0.71],
    "F1-score": [0.77, 0.86, 0.73]
})

metrics_melted = metrics.melt(
    id_vars="Sentiment",
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=metrics_melted,
    x="Sentiment",
    y="Score",
    hue="Metric"
)

plt.title("DistilBERT Performance by Sentiment Class")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("results/classification_metrics.png")
plt.show()


print("\nAll visualizations saved successfully in the results/ folder!")
