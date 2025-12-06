"""
FastAPI main application for the Meghalaya Land Dispute Risk Prediction API.
"""

import os
import sys
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Import models and utilities
from api.models import (
    LandParcelInput, BatchPredictionRequest, BatchPredictionResponse,
    RiskPrediction, ModelInfo, HealthCheck, ErrorResponse,
    FeatureImportance, PredictionExplanation, RiskLevel
)
from utils.config import get_config
from data.preprocessor import LandDisputeDataPreprocessor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Meghalaya Land Dispute Risk Prediction API",
    description="API for predicting land-related dispute risks in Meghalaya",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Load configuration
config = get_config()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.security.cors.get('allow_origins', ["*"]),
    allow_credentials=config.security.cors.get('allow_credentials', True),
    allow_methods=config.security.cors.get('allow_methods', ["*"]),
    allow_headers=config.security.cors.get('allow_headers', ["*"]),
)

# Global variables for model and preprocessor
model = None
preprocessor = None
feature_columns = []
risk_level_map = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Critical'}
model_info_cache = None


@app.on_event("startup")
async def startup_event():
    """Initialize model and preprocessor on startup."""
    global model, preprocessor, feature_columns, model_info_cache

    try:
        logger.info("Loading model and preprocessor...")

        # Load preprocessor
        preprocessor_path = Path("models/preprocessor.pkl")
        if preprocessor_path.exists():
            preprocessor = LandDisputeDataPreprocessor()
            preprocessor.load_preprocessor(preprocessor_path)
            feature_columns = preprocessor.feature_columns
            logger.info("Preprocessor loaded successfully")
        else:
            logger.warning("Preprocessor not found. Feature engineering will be limited.")

        # Load model
        model_path = Path("models/best_model.pkl")
        if model_path.exists():
            import joblib
            model = joblib.load(model_path)
            logger.info("Model loaded successfully")
        else:
            raise FileNotFoundError("Model file not found")

        # Cache model info
        model_info_cache = ModelInfo(
            name="LightGBM Classifier",
            version="1.0.0",
            accuracy=0.998,  # Test accuracy from training
            last_updated=datetime.now(),
            features=feature_columns,
            target_classes=list(risk_level_map.values())
        )

        logger.info("API initialization complete")

    except Exception as e:
        logger.error(f"Error during initialization: {str(e)}")
        raise


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="InternalServerError",
            message="An unexpected error occurred",
            details={"detail": str(exc)}
        ).dict()
    )


def get_model() -> Any:
    """Dependency to get the loaded model."""
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    return model


def get_preprocessor() -> Optional[LandDisputeDataPreprocessor]:
    """Dependency to get the preprocessor."""
    return preprocessor


@app.get("/", response_model=HealthCheck)
async def root():
    """Root endpoint."""
    return HealthCheck(
        status="healthy",
        model_loaded=model is not None,
        version="1.0.0"
    )


@app.get("/health", response_model=HealthCheck)
async def health_check():
    """Health check endpoint."""
    return HealthCheck(
        status="healthy",
        model_loaded=model is not None,
        version="1.0.0"
    )


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information."""
    if model_info_cache is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model information not available"
        )
    return model_info_cache


@app.post("/predict", response_model=RiskPrediction)
async def predict_single(
    parcel: LandParcelInput,
    model: Any = Depends(get_model),
    preprocessor: Optional[LandDisputeDataPreprocessor] = Depends(get_preprocessor)
):
    """
    Predict risk for a single land parcel.

    Args:
        parcel: Land parcel data
        model: Loaded ML model
        preprocessor: Data preprocessor

    Returns:
        Risk prediction with details
    """
    try:
        start_time = time.time()

        # Convert input to DataFrame
        data_dict = parcel.dict()

        # Handle missing values with defaults
        defaults = {
            'elevation_m': 1000,
            'slope_deg': 15,
            'ownership_duration_years': 10,
            'market_value_per_sqm': 1000,
            'distance_urban_km': 5,
            'distance_road_km': 1,
            'distance_forest_km': 10,
            'distance_water_km': 5,
            'distance_mineral_km': 20,
            'population_density': 500,
            'development_index': 0.5,
            'infrastructure_access': 0.7,
            'historical_dispute_count': 0,
            'dispute_history_score': 0.1,
            'dispute_probability_raw': 0.2
        }

        # Fill missing values
        for key, default_value in defaults.items():
            if key not in data_dict or data_dict[key] is None:
                data_dict[key] = default_value

        # Create DataFrame
        df = pd.DataFrame([data_dict])

        # Preprocess data if preprocessor is available
        if preprocessor:
            df_processed = preprocessor.transform_new_data(df)
        else:
            # Basic preprocessing if preprocessor is not available
            df_processed = df.copy()

        # Ensure feature columns match
        for col in feature_columns:
            if col not in df_processed.columns:
                df_processed[col] = 0  # Default value

        df_processed = df_processed[feature_columns]

        # Make prediction
        prediction = model.predict(df_processed)[0]
        probabilities = None

        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df_processed)[0]
            probabilities = {
                risk_level_map[i]: float(p) for i, p in enumerate(proba)
            }

        # Convert prediction to risk level
        risk_level = risk_level_map.get(prediction, 'Unknown')
        risk_score = float(probabilities.get(risk_level, 0.0)) if probabilities else float(prediction / 3)

        # Calculate confidence score
        confidence = max(probabilities.values()) if probabilities else 0.5

        # Identify key risk factors (simplified)
        risk_factors = []
        if data_dict.get('historical_dispute_count', 0) > 0:
            risk_factors.append({"factor": "Historical disputes", "impact": 0.3})
        if data_dict.get('ownership_duration_years', 0) < 5:
            risk_factors.append({"factor": "Recent ownership change", "impact": 0.2})
        if data_dict.get('distance_urban_km', 0) < 2:
            risk_factors.append({"factor": "Urban proximity", "impact": 0.15})

        processing_time = time.time() - start_time

        return RiskPrediction(
            risk_level=RiskLevel(risk_level),
            risk_score=risk_score,
            probabilities=probabilities,
            key_risk_factors=risk_factors,
            confidence_score=confidence
        )

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: BatchPredictionRequest,
    model: Any = Depends(get_model),
    preprocessor: Optional[LandDisputeDataPreprocessor] = Depends(get_preprocessor)
):
    """
    Predict risks for multiple land parcels.

    Args:
        request: Batch prediction request
        model: Loaded ML model
        preprocessor: Data preprocessor

    Returns:
        Batch of risk predictions
    """
    try:
        start_time = time.time()

        # Convert inputs to list of dictionaries
        data_list = [parcel.dict() for parcel in request.parcels]

        # Apply defaults
        defaults = {
            'elevation_m': 1000,
            'slope_deg': 15,
            'ownership_duration_years': 10,
            'market_value_per_sqm': 1000,
            'distance_urban_km': 5,
            'distance_road_km': 1,
            'distance_forest_km': 10,
            'distance_water_km': 5,
            'distance_mineral_km': 20,
            'population_density': 500,
            'development_index': 0.5,
            'infrastructure_access': 0.7,
            'historical_dispute_count': 0,
            'dispute_history_score': 0.1,
            'dispute_probability_raw': 0.2
        }

        # Fill missing values for all parcels
        for data in data_list:
            for key, default_value in defaults.items():
                if key not in data or data[key] is None:
                    data[key] = default_value

        # Create DataFrame
        df = pd.DataFrame(data_list)

        # Preprocess data
        if preprocessor:
            df_processed = preprocessor.transform_new_data(df)
        else:
            df_processed = df.copy()

        # Ensure feature columns match
        for col in feature_columns:
            if col not in df_processed.columns:
                df_processed[col] = 0

        df_processed = df_processed[feature_columns]

        # Make predictions
        predictions = model.predict(df_processed)
        probabilities = None

        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(df_processed)

        # Build response
        prediction_results = []
        risk_level_counts = {level: 0 for level in risk_level_map.values()}

        for i, pred in enumerate(predictions):
            risk_level = risk_level_map.get(pred, 'Unknown')
            risk_score = float(probabilities[i][pred]) if probabilities is not None else float(pred / 3)

            prob_dict = None
            if request.include_probabilities and probabilities is not None:
                prob_dict = {
                    risk_level_map[j]: float(p) for j, p in enumerate(probabilities[i])
                }

            confidence = max(probabilities[i]) if probabilities is not None else 0.5

            # Simple risk factor identification
            risk_factors = []
            if data_list[i].get('historical_dispute_count', 0) > 0:
                risk_factors.append({"factor": "Historical disputes", "impact": 0.3})
            if data_list[i].get('ownership_duration_years', 0) < 5:
                risk_factors.append({"factor": "Recent ownership change", "impact": 0.2})

            prediction_results.append(RiskPrediction(
                risk_level=RiskLevel(risk_level),
                risk_score=risk_score,
                probabilities=prob_dict,
                key_risk_factors=risk_factors if request.include_feature_importance else None,
                confidence_score=confidence
            ))

            risk_level_counts[risk_level] += 1

        # Calculate summary statistics
        total_parcels = len(prediction_results)
        summary = {
            "total_parcels": total_parcels,
            "risk_distribution": {
                "Low": risk_level_counts['Low'],
                "Medium": risk_level_counts['Medium'],
                "High": risk_level_counts['High'],
                "Critical": risk_level_counts['Critical']
            },
            "high_risk_percentage": (
                (risk_level_counts['High'] + risk_level_counts['Critical']) / total_parcels * 100
            )
        }

        processing_time = time.time() - start_time

        return BatchPredictionResponse(
            predictions=prediction_results,
            summary=summary,
            processing_time_seconds=processing_time
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/explain/features", response_model=FeatureImportance)
async def get_feature_importance(model: Any = Depends(get_model)):
    """
    Get feature importance from the model.

    Returns:
        Feature importance scores
    """
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance = [
                {"feature": feature, "importance": float(importance)}
                for feature, importance in zip(feature_columns, importances)
            ]
            feature_importance.sort(key=lambda x: x['importance'], reverse=True)

            return FeatureImportance(
                features=feature_importance,
                model_name="LightGBM"
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Feature importance not available for this model"
            )

    except Exception as e:
        logger.error(f"Feature importance error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get feature importance: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=config.api.host,
        port=config.api.port,
        reload=config.api.reload,
        workers=1  # Set to 1 for now to avoid multiprocessing issues
    )