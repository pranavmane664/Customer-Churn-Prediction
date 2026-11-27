
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Load Dataset
df = pd.read_csv("data/customer_churn.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# 2. Separate Features and Target
X = df.drop(columns=["CustomerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# 3. Identify Column Types
numeric_features = [
    "SeniorCitizen",
    "Tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    "Gender",
    "Contract",
    "InternetService",
    "PaymentMethod"
]

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 6. Define Models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

best_model = None
best_f1 = -1
best_name = ""

# 7. Train and Evaluate
for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions,
                                zero_division=0)
    recall = recall_score(y_test, predictions,
                          zero_division=0)
    f1 = f1_score(y_test, predictions,
                  zero_division=0)

    print("\n-----------------------------")
    print("Model:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_name = name

# 8. Save Best Model
joblib.dump(
    {
        "model": best_model,
        "model_name": best_name,
        "features": list(X.columns)
    },
    "models/churn_model.pkl"
)

print("\n=============================")
print("BEST MODEL:", best_name)
print("BEST F1 SCORE:", round(best_f1, 4))
print("Model Saved Successfully!")
