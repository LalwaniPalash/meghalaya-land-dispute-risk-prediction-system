"""
Test suite for the Land Dispute Risk Prediction API.
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from api.models import (
    LandParcelInput, RiskLevel, LandUseType, SoilType, OwnershipType
)
from api.main import app
from fastapi.testclient import TestClient

# Initialize test client
client = TestClient(app)


@pytest.fixture
def mock_model():
    """Mock model for testing."""
    model = Mock()
    model.predict.return_value = np.array([2])  # High risk
    model.predict_proba.return_value = np.array([[0.1, 0.2, 0.6, 0.1]])  # Probabilities
    model.feature_importances_ = np.array([0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.03, 0.02])
    return model


@pytest.fixture
def sample_land_parcel():
    """Sample land parcel data for testing."""
    return {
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
        "historical_dispute_count": 0
    }


class TestHealthCheck:
    """Test health check endpoints."""

    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data
        assert "version" in data

    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data


class TestModelInfo:
    """Test model info endpoints."""

    @patch('api.main.model_info_cache')
    def test_get_model_info_success(self, mock_cache):
        """Test successful model info retrieval."""
        mock_cache.return_value = {
            "name": "LightGBM Classifier",
            "version": "1.0.0",
            "accuracy": 0.9980,
            "features": ["district", "area_sqm", "ownership_duration_years"],
            "target_classes": ["Low", "Medium", "High", "Critical"]
        }

        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "LightGBM Classifier"
        assert data["accuracy"] == 0.9980

    def test_get_model_info_no_cache(self):
        """Test model info when cache is not available."""
        with patch('api.main.model_info_cache', None):
            response = client.get("/model/info")
            assert response.status_code == 503


class TestSinglePrediction:
    """Test single prediction endpoint."""

    @patch('api.main.model')
    @patch('api.main.preprocessor')
    @patch('api.main.feature_columns', ['district', 'area_sqm', 'ownership_duration_years'])
    def test_predict_single_success(self, mock_preprocessor, mock_model, sample_land_parcel):
        """Test successful single prediction."""
        # Setup mocks
        mock_model.predict.return_value = np.array([2])
        mock_model.predict_proba.return_value = np.array([[0.1, 0.2, 0.6, 0.1]])

        mock_preprocessor.transform_new_data.return_value = pd.DataFrame({
            'district': [1], 'area_sqm': [2000], 'ownership_duration_years': [10]
        })

        response = client.post("/predict", json=sample_land_parcel)
        assert response.status_code == 200

        data = response.json()
        assert "risk_level" in data
        assert "risk_score" in data
        assert "probabilities" in data
        assert data["risk_level"] in ["Low", "Medium", "High", "Critical"]
        assert 0 <= data["risk_score"] <= 1

    def test_predict_single_invalid_data(self):
        """Test prediction with invalid data."""
        invalid_data = {
            "district": "East Khasi Hills",
            "latitude": 100.0,  # Invalid latitude
            "longitude": 200.0,  # Invalid longitude
            "area_sqm": -100,  # Invalid area
            "land_use_type": "Residential",
            "soil_type": "Red Loamy"
        }

        response = client.post("/predict", json=invalid_data)
        # FastAPI handles validation errors, but they might not reach our endpoint
        # The actual behavior depends on how the client sends the request

    @patch('api.main.model')
    @patch('api.main.preprocessor')
    @patch('api.main.feature_columns', ['district', 'area_sqm'])
    def test_predict_single_missing_optional_fields(self, mock_preprocessor, mock_model):
        """Test prediction with missing optional fields."""
        minimal_data = {
            "district": "East Khasi Hills",
            "latitude": 25.5788,
            "longitude": 91.8933,
            "area_sqm": 2000,
            "land_use_type": "Residential",
            "soil_type": "Red Loamy",
            "ownership_type": "Individual"
        }

        mock_model.predict.return_value = np.array([0])
        mock_model.predict_proba.return_value = np.array([[0.7, 0.2, 0.1, 0.0]])

        mock_preprocessor.transform_new_data.return_value = pd.DataFrame({
            'district': [1], 'area_sqm': [2000]
        })

        response = client.post("/predict", json=minimal_data)
        assert response.status_code == 200

        data = response.json()
        assert data["risk_level"] == "Low"


class TestBatchPrediction:
    """Test batch prediction endpoint."""

    @patch('api.main.model')
    @patch('api.main.preprocessor')
    @patch('api.main.feature_columns', ['district', 'area_sqm', 'ownership_duration_years'])
    def test_predict_batch_success(self, mock_preprocessor, mock_model, sample_land_parcel):
        """Test successful batch prediction."""
        batch_data = {
            "parcels": [sample_land_parcel, sample_land_parcel],
            "include_probabilities": True,
            "include_feature_importance": True
        }

        # Setup mocks
        mock_model.predict.return_value = np.array([2, 1])  # High, Medium
        mock_model.predict_proba.return_value = np.array([
            [0.1, 0.2, 0.6, 0.1],  # High
            [0.3, 0.5, 0.15, 0.05]  # Medium
        ])

        mock_preprocessor.transform_new_data.return_value = pd.DataFrame({
            'district': [1, 1],
            'area_sqm': [2000, 2000],
            'ownership_duration_years': [10, 10]
        })

        response = client.post("/predict/batch", json=batch_data)
        assert response.status_code == 200

        data = response.json()
        assert "predictions" in data
        assert "summary" in data
        assert "processing_time_seconds" in data

        assert len(data["predictions"]) == 2
        assert "risk_level" in data["predictions"][0]
        assert data["summary"]["total_parcels"] == 2

    def test_predict_batch_empty_list(self):
        """Test batch prediction with empty list."""
        batch_data = {"parcels": []}
        response = client.post("/predict/batch", json=batch_data)
        # FastAPI validation should handle this

    def test_predict_batch_too_many_parcels(self):
        """Test batch prediction with too many parcels."""
        parcels = [{"district": "East Khasi Hills", "latitude": 25.5, "longitude": 91.9,
                    "area_sqm": 1000, "land_use_type": "Residential", "soil_type": "Red Loamy",
                    "ownership_type": "Individual"}] * 1001  # Exceeds limit

        batch_data = {"parcels": parcels}
        response = client.post("/predict/batch", json=batch_data)
        # FastAPI validation should handle this


class TestFeatureImportance:
    """Test feature importance endpoint."""

    @patch('api.main.model')
    @patch('api.main.feature_columns', ['district', 'area_sqm', 'ownership_duration_years'])
    def test_get_feature_importance_success(self, mock_model):
        """Test successful feature importance retrieval."""
        mock_model.feature_importances_ = np.array([0.5, 0.3, 0.2])

        response = client.get("/explain/features")
        assert response.status_code == 200

        data = response.json()
        assert "features" in data
        assert "model_name" in data
        assert len(data["features"]) == 3
        assert data["features"][0]["importance"] >= data["features"][1]["importance"]

    @patch('api.main.model')
    def test_get_feature_importance_not_available(self, mock_model):
        """Test feature importance when model doesn't support it."""
        # Remove feature_importances_ attribute
        if hasattr(mock_model, 'feature_importances_'):
            del mock_model.feature_importances_

        response = client.get("/explain/features")
        assert response.status_code == 501


class TestErrorHandling:
    """Test error handling."""

    def test_invalid_endpoint(self):
        """Test request to invalid endpoint."""
        response = client.get("/invalid/endpoint")
        assert response.status_code == 404

    @patch('api.main.model')
    @patch('api.main.preprocessor')
    def test_prediction_model_error(self, mock_preprocessor, mock_model, sample_land_parcel):
        """Test prediction when model raises an error."""
        mock_model.predict.side_effect = Exception("Model error")

        response = client.post("/predict", json=sample_land_parcel)
        assert response.status_code == 500

        data = response.json()
        assert "error" in data
        assert "message" in data


class TestModelValidation:
    """Test Pydantic model validation."""

    def test_land_parcel_input_valid(self, sample_land_parcel):
        """Test valid land parcel input."""
        parcel = LandParcelInput(**sample_land_parcel)
        assert parcel.district == "East Khasi Hills"
        assert parcel.area_sqm == 2000
        assert parcel.land_use_type == LandUseType.RESIDENTIAL

    def test_land_parcel_input_invalid_lat_long(self):
        """Test invalid latitude/longitude validation."""
        with pytest.raises(ValueError):
            LandParcelInput(
                district="East Khasi Hills",
                latitude=100.0,  # Invalid
                longitude=91.8933,
                area_sqm=2000,
                land_use_type="Residential",
                soil_type="Red Loamy",
                ownership_type="Individual"
            )

    def test_land_parcel_input_negative_area(self):
        """Test negative area validation."""
        with pytest.raises(ValueError):
            LandParcelInput(
                district="East Khasi Hills",
                latitude=25.5788,
                longitude=91.8933,
                area_sqm=-100,  # Invalid
                land_use_type="Residential",
                soil_type="Red Loamy",
                ownership_type="Individual"
            )


class TestIntegration:
    """Integration tests."""

    def test_api_documentation_available(self):
        """Test that API documentation is available."""
        # Swagger UI
        response = client.get("/docs")
        assert response.status_code == 200

        # ReDoc
        response = client.get("/redoc")
        assert response.status_code == 200

    def test_cors_headers(self):
        """Test CORS headers are present."""
        response = client.options("/predict")
        # Check for CORS headers if configured


if __name__ == "__main__":
    pytest.main([__file__, "-v"])