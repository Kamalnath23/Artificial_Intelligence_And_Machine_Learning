import pandas as pd
from sklearn.linear_model import LogisticRegression

data = {
    "Execution_Time": [5, 20, 8, 25, 7],
    "Previous_Failures": [0, 3, 1, 4, 0],
    "Result": [0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[["Execution_Time", "Previous_Failures"]]
y = df["Result"]

model = LogisticRegression()
model.fit(X, y)

# Predict new test
new_test = [[15, 2]]
prediction = model.predict(new_test)

print("Fail" if prediction[0] == 1 else "Pass")