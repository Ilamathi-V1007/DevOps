from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import (
    RegressionRequest,
    RegressionResponse,
    ClassificationRequest,
    ClassificationResponse,
    HealthResponse,
)
from app.predictor import Predictor

app = FastAPI(
    title="Lab 4 MLOps API",
    description="Dual ML model microservice: Diabetes regression + Titanic survival classification.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = Predictor()


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    return HealthResponse(
        status="ok",
        regression_model_loaded=predictor.regression_model is not None,
        classification_model_loaded=predictor.classification_model is not None,
    )


@app.post("/predict/regression", response_model=RegressionResponse, tags=["Prediction"])
def predict_regression(request: RegressionRequest):
    try:
        pred = predictor.predict_regression(request.model_dump())
        return RegressionResponse(prediction=pred)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/classification", response_model=ClassificationResponse, tags=["Prediction"])
def predict_classification(request: ClassificationRequest):
    try:
        survived, proba = predictor.predict_classification(request.model_dump())
        return ClassificationResponse(survived=survived, survival_probability=proba)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/", tags=["Health"])
def root():
    return {"message": "Lab 4 MLOps API is running. See /docs for interactive Swagger UI."}
