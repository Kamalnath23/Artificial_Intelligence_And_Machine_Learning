import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Sample dataset
data = {
    "email": [
        "Win money now",
        "Limited offer just for you",
        "Meeting tomorrow at 10",
        "Project discussion",
        "Earn cash fast",
        "Team lunch today"
    ],
    "label": [1, 1, 0, 0, 1, 0]
}

df = pd.DataFrame(data)

# Convert text → numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["email"])
y = df["label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
test_email = ["Win cash prize now"]
test_vector = vectorizer.transform(test_email)

prediction = model.predict(test_vector)

print("Spam" if prediction[0] == 1 else "Not Spam")