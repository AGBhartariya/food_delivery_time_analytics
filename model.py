"""
model.py
--------
Predicts delivery time (minutes) from order/partner/environment features,
using the SQL-derived insights (traffic, weather, festival, rating tier)
as engineered features. Compares a baseline (mean predictor) against
Linear Regression and Random Forest, and reports business-relevant metrics.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("orders.csv")

target = "Time_taken_min"
categorical_features = ["City", "Weather_conditions", "Road_traffic_density",
                         "Type_of_order", "Type_of_vehicle", "Festival"]
numeric_features = ["Delivery_person_Age", "Delivery_person_Ratings", "Distance_km",
                     "Vehicle_condition", "multiple_deliveries", "Order_Hour"]

X = df[categorical_features + numeric_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
], remainder="passthrough")

# Baseline: always predict the mean
baseline_pred = np.full_like(y_test, y_train.mean(), dtype=float)
baseline_mae = mean_absolute_error(y_test, baseline_pred)

results = {"Baseline (mean)": (baseline_mae, 0.0)}

for name, model in [
    ("Linear Regression", LinearRegression()),
    ("Random Forest", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)),
]:
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results[name] = (mae, r2)

print(f"{'Model':<22}{'MAE (min)':<14}{'R2':<10}")
print("-" * 46)
for name, (mae, r2) in results.items():
    print(f"{name:<22}{mae:<14.2f}{r2:<10.3f}")

improvement = 100 * (baseline_mae - results["Random Forest"][0]) / baseline_mae
print(f"\nRandom Forest reduces prediction error by {improvement:.1f}% vs a naive mean-time baseline.")
print("Business framing: tighter delivery-time estimates -> more accurate customer-facing ETAs,")
print("which directly affects customer trust and reduces support tickets for late deliveries.")

# Feature importance (Random Forest)
rf_pipe = Pipeline([("prep", preprocessor),
                     ("model", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42))])
rf_pipe.fit(X_train, y_train)
feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_
top_features = sorted(zip(feature_names, importances), key=lambda x: -x[1])[:8]

print("\nTop 8 features driving delivery time predictions:")
for feat, imp in top_features:
    print(f"  {feat:<40} {imp:.3f}")
