# Lab 09: FastAPI prediction API
# Install: pip install fastapi uvicorn joblib scikit-learn
# Run: uvicorn api:app --reload
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI(title="Iris Prediction API")
model = joblib.load("iris_model.joblib")

class IrisInput(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: IrisInput):
    features = [[
        data.sepal_length, data.sepal_width,
        data.petal_length, data.petal_width
    ]]
    prediction = int(model.predict(features)[0])
    labels = ["setosa", "versicolor", "virginica"]
    return {"class_id": prediction, "class_name": labels[prediction]}
