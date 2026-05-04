import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

# 1. LOAD ORIGINAL DATA
data = pd.read_csv("data.csv")

# Handle missing
data = data.fillna(0)

# 2. GENERATE EXTRA DATA
np.random.seed(42)

extra_rows = 50

extra_data = pd.DataFrame({
    "income": np.random.randint(12000, 60000, extra_rows),
    "electricity": np.random.randint(500, 2500, extra_rows),
    "recharge": np.random.randint(100, 600, extra_rows),
    "loan": np.random.randint(80000, 250000, extra_rows),
    "credit_history": np.random.randint(0, 2, extra_rows)
})

# Generate result logically
extra_data["result"] = extra_data.apply(
    lambda row: 1 if (row["income"] > 25000 and row["credit_history"] == 1 and row["loan"] < 180000) else 0,
    axis=1
)

# 3. COMBINE DATA
data = pd.concat([data, extra_data], ignore_index=True)

# 4. SPLIT FEATURES
X = data[['income','electricity','recharge','loan','credit_history']]
y = data['result']

# 5. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. TRAIN MODEL
model = DecisionTreeClassifier(max_depth=4)
model.fit(X_train, y_train)

# 7. EVALUATE
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nFeature Importance:", model.feature_importances_)

# 8. SAVE MODEL
pickle.dump(model, open("model.pkl", "wb"))

print("\n✅ Model trained and saved successfully!")