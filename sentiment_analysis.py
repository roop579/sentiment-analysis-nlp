# sentiment_analysis.py
# Sentiment Analysis of Customer Reviews using NLP

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load dataset
# Example CSV with columns: 'Review', 'Sentiment' (1=Positive, 0=Negative)
data = pd.read_csv("customer_reviews_large.csv")

# Step 2: Preprocess text
# Lowercase, remove punctuation and stop words will be handled by TfidfVectorizer
# TF-IDF vectorization
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X = tfidf.fit_transform(data['Review'])
y = data['Sentiment']

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Make predictions
y_pred = model.predict(X_test)

# Step 6: Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 7: Predict sentiment for new review
# new_review = ["The product was amazing and delivery was fast!"]
# new_tfidf = tfidf.transform(new_review)
# predicted_sentiment = model.predict(new_tfidf)
# print("Predicted Sentiment:", "Positive" if predicted_sentiment[0]==1 else "Negative")
