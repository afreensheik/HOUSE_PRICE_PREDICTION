"""
Train and compare regression models for the California Housing dataset.
Run: python train_model.py
The dataset is downloaded by scikit-learn on first run and cached locally.
"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

print("Loading California Housing dataset...")
housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target  # Target is in units of $100,000.

# Save a copy for transparency and reproducibility.
dataset = X.copy()
dataset["MedHouseVal"] = y
dataset.to_csv(DATA_DIR / "california_housing.csv", index=False)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Ridge Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeRegressor(max_depth=12, random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=120, max_depth=18, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ))
    ])
}

results = []
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    results.append({
        "Model": name,
        "R2 Score": float(r2_score(y_test, predictions)),
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(mean_squared_error(y_test, predictions) ** 0.5)
    })
    joblib.dump(model, MODEL_DIR / (name.lower().replace(" ", "_") + ".joblib"))

metrics = pd.DataFrame(results).sort_values("R2 Score", ascending=False)
metrics.to_csv(MODEL_DIR / "model_metrics.csv", index=False)
with open(MODEL_DIR / "feature_names.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, indent=2)

best_model_name = str(metrics.iloc[0]["Model"])
with open(MODEL_DIR / "best_model.json", "w", encoding="utf-8") as f:
    json.dump({"best_model": best_model_name}, f, indent=2)

print("\nModel comparison:")
print(metrics.to_string(index=False))
print(f"\nBest model by R2 Score: {best_model_name}")
print("Training complete. Files saved in the models/ and data/ folders.")
