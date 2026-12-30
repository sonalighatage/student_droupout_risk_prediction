import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import dump

TARGET = "Dropout"
FEATURES = ["GPA", "Semester_GPA", "CGPA", "Stress_Index", "Attendance_Rate", "Assignment_Delay_Days"]

def main():
    df = pd.read_csv("student_dropout_dataset_v3.csv")
    missing = [c for c in [TARGET, *FEATURES] if c not in df.columns]
    if missing: raise ValueError(f"Missing dataset columns: {missing}")
    X = df[FEATURES].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = y.notna(); X, y = X.loc[valid], y.loc[valid]
    nums = X.select_dtypes(include="number").columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    parts = []
    if nums: parts.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), nums))
    if cats: parts.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cats))
    pipe = Pipeline([("preprocess", ColumnTransformer(parts)), ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
    pipe.fit(Xtr, ytr); pred = pipe.predict(Xte)
    metrics = {"MAE": float(mean_absolute_error(yte, pred)), "RMSE": float(mean_squared_error(yte, pred)**.5), "R2": float(r2_score(yte, pred)), "features": FEATURES, "target_min": float(y.min()), "target_max": float(y.max())}
    dump(pipe, "model.joblib", compress=3)
    with open("model_metrics.json", "w") as f: json.dump(metrics, f, indent=2)
    print("Saved model.joblib"); print(json.dumps(metrics, indent=2))
if __name__ == "__main__": main()