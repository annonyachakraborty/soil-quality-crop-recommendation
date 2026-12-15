from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(
    BASE_DIR / "dataset" / "Crop_recommendation.csv"
)

# Select input features
features = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

X = df[features]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

report = classification_report(y_test, predictions)

# Display results
print("\nMODEL TRAINING COMPLETED")
print("-------------------------")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Crop Classes:", y.nunique())
print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(report)

# Save trained model
(BASE_DIR / "models").mkdir(exist_ok=True)
(BASE_DIR / "reports").mkdir(exist_ok=True)

joblib.dump(
    model,
    BASE_DIR / "models" / "crop_model.pkl"
)

# Save evaluation report
(BASE_DIR / "reports" / "model_evaluation.txt").write_text(
    f"Model: Random Forest Classifier\n"
    f"Training Samples: {len(X_train)}\n"
    f"Testing Samples: {len(X_test)}\n"
    f"Accuracy: {accuracy * 100:.2f}%\n\n"
    f"{report}",
    encoding="utf-8"
)

print("\nModel saved successfully!")
print("Evaluation report saved successfully!")
