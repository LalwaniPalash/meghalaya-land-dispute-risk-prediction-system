"""
Pydantic models for the API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class LandUseType(str, Enum):
    """Land use type enumeration."""
    AGRICULTURAL = "Agricultural"
    RESIDENTIAL = "Residential"
    COMMERCIAL = "Commercial"
    FOREST = "Forest"
    INDUSTRIAL = "Industrial"
    INSTITUTIONAL = "Institutional"
    BARREN = "Barren"
    WATER_BODY = "Water Body"


class SoilType(str, Enum):
    """Soil type enumeration."""
    RED_LOAMY = "Red Loamy"
    LATERITE = "Laterite"
    ALLUVIAL = "Alluvial"
    FOREST_SOIL = "Forest Soil"
    GRAVELLY = "Gravelly"
    CLAY_LOAM = "Clay Loam"
    SANDY_LOAM = "Sandy Loam"


class OwnershipType(str, Enum):
    """Ownership type enumeration."""
    INDIVIDUAL = "Individual"
    FAMILY = "Family"
    COMMUNITY = "Community"
    GOVERNMENT = "Government"
    JOINT_FAMILY = "Joint Family"
    CLAN = "Clan"
    TRIBAL_COUNCIL = "Tribal Council"


class RiskLevel(str, Enum):
    """Risk level enumeration."""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


class DisputeType(str, Enum):
    """Dispute type enumeration."""
    BOUNDARY_DISPUTE = "Boundary Dispute"
    TITLE_DISPUTE = "Title Dispute"
    INHERITANCE_DISPUTE = "Inheritance Dispute"
    POSSESSION_DISPUTE = "Possession Dispute"
    TENANCY_DISPUTE = "Tenancy Dispute"
    MORTGAGE_DISPUTE = "Mortgage Dispute"


class LandParcelInput(BaseModel):
    """Input model for land parcel prediction request."""

    # Location information
    district: str = Field(..., description="District name")
    latitude: float = Field(..., ge=24.0, le=27.0, description="Latitude coordinate")
    longitude: float = Field(..., ge=89.0, le=93.0, description="Longitude coordinate")

    # Land characteristics
    area_sqm: float = Field(..., gt=0, description="Area in square meters")
    land_use_type: LandUseType = Field(..., description="Type of land use")
    soil_type: SoilType = Field(..., description="Soil type")
    elevation_m: Optional[float] = Field(None, ge=0, description="Elevation in meters")
    slope_deg: Optional[float] = Field(None, ge=0, le=90, description="Slope in degrees")

    # Ownership information
    ownership_type: OwnershipType = Field(..., description="Type of ownership")
    ownership_duration_years: Optional[int] = Field(None, ge=0, description="Ownership duration in years")

    # Market information
    market_value_per_sqm: Optional[float] = Field(None, ge=0, description="Market value per square meter")

    # Infrastructure access
    distance_urban_km: Optional[float] = Field(None, ge=0, description="Distance to nearest urban center in km")
    distance_road_km: Optional[float] = Field(None, ge=0, description="Distance to nearest road in km")

    # Additional context
    historical_dispute_count: Optional[int] = Field(0, ge=0, description="Number of historical disputes")
    dispute_type: Optional[DisputeType] = Field(None, description="Type of historical dispute")

    class Config:
        schema_extra = {
            "example": {
                "district": "East Khasi Hills",
                "latitude": 25.5788,
                "longitude": 91.8933,
                "area_sqm": 2000,
                "land_use_type": "Residential",
                "soil_type": "Red Loamy",
                "elevation_m": 1500,
                "slope_deg": 15,
                "ownership_type": "Individual",
                "ownership_duration_years": 10,
                "market_value_per_sqm": 1000,
                "distance_urban_km": 5,
                "distance_road_km": 0.5,
                "historical_dispute_count": 0,
                "dispute_type": None
            }
        }


class BatchPredictionRequest(BaseModel):
    """Model for batch prediction requests."""
    parcels: List[LandParcelInput] = Field(..., min_items=1, max_items=1000,
                                          description="List of land parcels for prediction")
    include_probabilities: Optional[bool] = Field(False, description="Include probability scores")
    include_feature_importance: Optional[bool] = Field(False, description="Include feature importance scores")


class RiskPrediction(BaseModel):
    """Model for individual risk prediction result."""

    # Core prediction
    risk_level: RiskLevel = Field(..., description="Predicted risk level")
    risk_score: float = Field(..., ge=0, le=1, description="Risk score (0-1)")

    # Probabilities for each class
    probabilities: Optional[Dict[str, float]] = Field(None, description="Probability for each risk level")

    # Risk factors
    key_risk_factors: Optional[List[Dict[str, Any]]] = Field(None, description="Top risk factors")

    # Metadata
    prediction_timestamp: datetime = Field(default_factory=datetime.now,
                                          description="Timestamp of prediction")
    model_version: str = Field("1.0.0", description="Model version used")
    confidence_score: Optional[float] = Field(None, ge=0, le=1, description="Confidence in prediction")


class BatchPredictionResponse(BaseModel):
    """Model for batch prediction response."""
    predictions: List[RiskPrediction] = Field(..., description="Prediction results")
    summary: Dict[str, Any] = Field(..., description="Summary statistics")
    processing_time_seconds: float = Field(..., description="Total processing time")


class ModelInfo(BaseModel):
    """Model information response."""
    name: str = Field(..., description="Model name")
    version: str = Field(..., description="Model version")
    accuracy: float = Field(..., ge=0, le=1, description="Model accuracy")
    last_updated: datetime = Field(..., description="Last update timestamp")
    features: List[str] = Field(..., description="List of features used")
    target_classes: List[str] = Field(..., description="List of target classes")


class HealthCheck(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(default_factory=datetime.now)
    model_loaded: bool = Field(..., description="Whether model is loaded")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: datetime = Field(default_factory=datetime.now)


class FeatureImportance(BaseModel):
    """Feature importance response."""
    features: List[Dict[str, float]] = Field(..., description="Feature importance scores")
    model_name: str = Field(..., description="Model name")


class PredictionExplanation(BaseModel):
    """Prediction explanation response."""
    prediction: RiskPrediction
    feature_contributions: Dict[str, float] = Field(..., description="SHAP values or feature contributions")
    counterfactual: Optional[Dict[str, Any]] = Field(None, description="What-if scenarios")

    class Config:
        schema_extra = {
            "example": {
                "prediction": {
                    "risk_level": "High",
                    "risk_score": 0.85,
                    "probabilities": {
                        "Low": 0.01,
                        "Medium": 0.09,
                        "High": 0.80,
                        "Critical": 0.10
                    }
                },
                "feature_contributions": {
                    "historical_dispute_count": 0.35,
                    "ownership_duration_years": -0.20,
                    "development_index": 0.25,
                    "distance_urban_km": 0.15,
                    "land_use_type": 0.10
                },
                "counterfactual": {
                    "ownership_duration_years": 30,
                    "predicted_risk": "Medium",
                    "risk_score": 0.45
                }
            }
        }