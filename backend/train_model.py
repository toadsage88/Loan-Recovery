import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# 1. Load dataset
df = pd.read_csv("loan_data.csv")

# 2. Check that target column exists
if "loan_status" not in df.columns:
    raise ValueError("Column 'loan_status' not found in loan_data.csv")

# loan_status: 1 = repaid, 0 = default
y = df["loan_status"]
X = df.drop("loan_status", axis=1)

# 3. Drop rows with all NaNs
X = X.dropna(how="all")
y = y.loc[X.index]

# 4. One-hot encode categorical columns
X_encoded = pd.get_dummies(X, drop_first=True)

# Fill missing with median
X_encoded = X_encoded.fillna(X_encoded.median())

feature_cols = X_encoded.columns.tolist()

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# 7. Eval
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

# 8. Save
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("features.pkl", "wb") as f:
    pickle.dump(feature_cols, f)

print("Saved model.pkl and features.pkl")
