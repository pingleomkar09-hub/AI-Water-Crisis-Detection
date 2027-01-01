import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "water_potability.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "water_model.pkl"

# Check dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Place water_potability.csv "
        "inside the data folder."
    )

# Load dataset
data = pd.read_csv(DATA_PATH)

# Select input features
features = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]

target = "Potability"

# Check required columns
required_columns = features + [target]

missing_columns = [
    col for col in required_columns
    if col not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

# Prepare data
X = data[features].apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(data[target], errors="coerce")

valid_rows = y.isin([0, 1])

X = X.loc[valid_rows]
y = y.loc[valid_rows].astype(int)

# Remove completely empty feature columns
usable_features = [
    col for col in features
    if X[col].notna().any()
]

X = X[usable_features]

if len(X) < 20 or y.nunique() != 2:
    raise ValueError(
        "Dataset needs at least 20 labelled rows "
        "and both target classes."
    )

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build machine learning pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train model
print("Training water quality prediction model...")

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL TRAINING COMPLETED")
print("------------------------")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save trained model
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": usable_features
    },
    MODEL_PATH
)

print("\nModel saved successfully!")
print(f"Location: {MODEL_PATH}")