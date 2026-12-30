import os, json
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from joblib import load

with open("model_metrics.json") as f: METRICS = json.load(f)
model = load(os.getenv("MODEL_PATH", "model.joblib"))
FEATURES = METRICS["features"]
app = FastAPI(title="Student Dropout Regression API")
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:8080"), "http://localhost:8080"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
class Student(BaseModel):
    GPA: float
    Semester_GPA: float
    CGPA: float
    Stress_Index: float
    Attendance_Rate: float
    Assignment_Delay_Days: float
@app.get("/health")
def health(): return {"status": "ok", "model": "RandomForestRegressor"}
@app.post("/predict")
def predict(student: Student):
    try:
        row = pd.DataFrame([student.model_dump()])[FEATURES]
        score = float(model.predict(row)[0])
        score = min(max(score, METRICS["target_min"]), METRICS["target_max"])
        return {"prediction": round(score, 4), "interpretation": "Higher score indicates greater dropout risk", "model_type": "regression", "metrics": {k: METRICS[k] for k in ["MAE", "RMSE", "R2"]}}
    except Exception as e: raise HTTPException(status_code=400, detail=str(e))
