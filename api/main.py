"""
FastAPI ML Inference API
Provides endpoints for model predictions and health checks
"""

import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

# Initialize FastAPI app
app = FastAPI(
    title="MLOps Loan Prediction API",
    description="API for predicting loan approval using ML model",
    version="1.0.0"
)

# Global model variable
model_data = None


class PredictionInput(BaseModel):
    """Input schema for prediction"""
    age: int = Field(..., ge=18, le=100, description="Age of the applicant")
    income: float = Field(..., ge=0, description="Annual income")
    credit_score: int = Field(..., ge=300, le=850, description="Credit score")
    years_employed: int = Field(..., ge=0, description="Years of employment")
    
    class Config:
        json_schema_extra = {
            "example": {
                "age": 35,
                "income": 75000,
                "credit_score": 720,
                "years_employed": 8
            }
        }


class PredictionOutput(BaseModel):
    """Output schema for prediction"""
    prediction: int
    probability: float
    loan_status: str
    message: str


class BatchPredictionInput(BaseModel):
    """Input schema for batch predictions"""
    instances: List[PredictionInput]


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    version: str


def load_model():
    """Load the trained model"""
    global model_data
    
    model_path = 'models/model.pkl'
    
    # Try different paths for Docker/local
    if not os.path.exists(model_path):
        model_path = '/app/models/model.pkl'
    
    if os.path.exists(model_path):
        model_data = joblib.load(model_path)
        print(f"Model loaded from: {model_path}")
        return True
    else:
        print(f"Warning: Model not found at {model_path}")
        return False


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model()


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API info"""
    return {
        "message": "Welcome to MLOps Loan Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model_data is not None,
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
async def predict(input_data: PredictionInput):
    """
    Make a prediction for loan approval
    
    Returns prediction (0 or 1), probability, and status message
    """
    if model_data is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure model.pkl exists."
        )
    
    try:
        # Prepare input features
        features = np.array([[
            input_data.age,
            input_data.income,
            input_data.credit_score,
            input_data.years_employed
        ]])
        
        # Scale features
        scaler = model_data['scaler']
        model = model_data['model']
        
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        # Determine status
        loan_status = "APPROVED" if prediction == 1 else "REJECTED"
        
        return PredictionOutput(
            prediction=int(prediction),
            probability=round(float(probability), 4),
            loan_status=loan_status,
            message=f"Loan application is {loan_status} with {probability*100:.2f}% confidence"
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(input_data: BatchPredictionInput):
    """
    Make batch predictions for multiple loan applications
    """
    if model_data is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure model.pkl exists."
        )
    
    try:
        results = []
        for instance in input_data.instances:
            # Prepare features
            features = np.array([[
                instance.age,
                instance.income,
                instance.credit_score,
                instance.years_employed
            ]])
            
            scaler = model_data['scaler']
            model = model_data['model']
            
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0][1]
            
            results.append({
                "prediction": int(prediction),
                "probability": round(float(probability), 4),
                "loan_status": "APPROVED" if prediction == 1 else "REJECTED"
            })
        
        return {"predictions": results, "count": len(results)}
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get information about the loaded model"""
    if model_data is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    return {
        "model_type": type(model_data['model']).__name__,
        "feature_names": model_data.get('feature_names', []),
        "n_estimators": getattr(model_data['model'], 'n_estimators', None),
        "max_depth": getattr(model_data['model'], 'max_depth', None)
    }


# For running with uvicorn directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
