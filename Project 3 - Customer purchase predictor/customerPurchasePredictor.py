import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Step 1: Create Dataset
# -----------------------------
data = {
    "Age": [22, 25, 47, 52, 46, 56, 23, 27, 35, 40],
    "Salary": [15000, 18000, 52000, 110000, 75000, 130000, 20000, 22000, 48000, 65000],
    "Gender": ["Male", "Female", "Female", "Male", "Female", "Male", "Male", "Female", "Male", "Female"],
    "Browsing_Time": [5, 10, 30, 45, 20, 50, 8, 12, 25, 35],
    "Device": ["Mobile", "Desktop", "Mobile", "Desktop", "Tablet", "Mobile", "Tablet", "Desktop", "Mobile", "Desktop"],
    "Purchased": [0, 0, 1, 1, 1, 1, 0, 0, 1, 1]
}

df = pd.DataFrame(data)

print("📊 Dataset:\n", df)

# -----------------------------
# Step 2: Encode Categorical Data
# -----------------------------
le_gender = LabelEncoder()
le_device = LabelEncoder()

df["Gender"] = le_gender.fit_transform(df["Gender"])
df["Device"] = le_device.fit_transform(df["Device"])

# -----------------------------
# Step 3: Split Features & Label
# -----------------------------
X = df[["Age", "Salary", "Gender", "Browsing_Time", "Device"]]
y = df["Purchased"]

# -----------------------------
# Step 4: Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 5: Feature Scaling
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
# Step 6: Train Model (Random Forest)
# -----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\n✅ Model trained successfully!")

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
def predict_user(age, salary, gender, browsing_time, device):
    # Encode inputs
    gender_encoded = le_gender.transform([gender])[0]
    device_encoded = le_device.transform([device])[0]

    # Create DataFrame
    new_data = pd.DataFrame([[
        age, salary, gender_encoded, browsing_time, device_encoded
    ]], columns=X.columns)

    # Scale
    new_scaled = scaler.transform(new_data)

    # Predict
    result = model.predict(new_scaled)[0]

    return "Will Purchase 🛒" if result == 1 else "Will NOT Purchase ❌"


# Example prediction
print("\n🧪 New User Prediction:",
      predict_user(30, 40000, "Male", 15, "Mobile"))