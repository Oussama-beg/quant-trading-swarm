
import joblib

# Load the trained model
model = joblib.load("models/news_sentiment_model.pkl")

print("====================================")
print("       NEWS SENTIMENT ANALYZER")
print("====================================")

while True:
    news = input("\nEnter financial news (or type 'exit'): ")

    if news.lower() == "exit":
        print("Goodbye!")
        break

    if not news.strip():
        print("Please enter some news.")
        continue

    # Predict sentiment
    prediction = model.predict([news])[0]

    # Get prediction probabilities
    probabilities = model.predict_proba([news])[0]

    # Get confidence of predicted class
    confidence = max(probabilities)

    print("\n===== PREDICTION =====")
    print("News:", news)
    print("Sentiment:", prediction.upper())
    print("Confidence:", round(confidence * 100, 2), "%")
