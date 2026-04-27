import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Step 1: Create Dataset
# -----------------------------
data = {
    "Age": [22, 25, 47, 52, 46, 56, 23, 27, 35, 40],
    "Salary": [15000, 18000, 52000, 110000, 75000, 130000, 20000, 22000, 48000, 65000],
    "Purchased": [0, 0, 1, 1, 1, 1, 0, 0, 1, 1]
}

df = pd.DataFrame(data)

print("📊 Dataset:\n", df)

# -----------------------------
# Step 2: Split Features & Labels
# -----------------------------
X = df[["Age", "Salary"]]
y = df["Purchased"]

# -----------------------------
# Step 3: Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Feature Scaling (keep DataFrame)
# -----------------------------
scaler = StandardScaler()

X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X.columns
)

X_test = pd.DataFrame(
    scaler.transform(X_test),
    columns=X.columns
)

# -----------------------------
# Step 5: Train Model
# -----------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

print("\n✅ Model trained successfully!")

# -----------------------------
# Step 6: Model Insights
# -----------------------------
print("\n📌 Coefficients:", model.coef_)
print("📌 Intercept:", model.intercept_)

# -----------------------------
# Step 7: Predictions
# -----------------------------
y_pred = model.predict(X_test)

print("\n🔮 Predictions:", y_pred)
print("🎯 Actual:     ", y_test.values)

# -----------------------------
# Step 8: Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\n📈 Accuracy:", accuracy)

# -----------------------------
# Step 9: Predict New User
# -----------------------------
def predict_user(age, salary):
    new_data = pd.DataFrame([[age, salary]], columns=X.columns)
    new_scaled = scaler.transform(new_data)
    result = model.predict(new_scaled)[0]

    return "Will Purchase 🛒" if result == 1 else "Will NOT Purchase ❌"


# Example Prediction
print("\n🧪 New User (Age=30, Salary=40000):",
      predict_user(30, 40000))