# API Reference Documentation

## Base URL

```
https://api.meghalaya-land-dispute.com/v1
```

For local development:
```
http://localhost:8000
```

## Authentication

Currently, the API operates without authentication for development purposes. Production deployment will include API key-based authentication.

## Endpoints

### Health Check

#### GET /health

Check if the API is running and the model is loaded.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-12-06T10:00:00Z",
  "model_loaded": true,
  "version": "1.0.0"
}
```

### Model Information

#### GET /model/info

Get information about the loaded model.

**Response:**
```json
{
  "name": "LightGBM Classifier",
  "version": "1.0.0",
  "accuracy": 0.9980,
  "last_updated": "2025-12-06T10:00:00Z",
  "features": ["district", "area_sqm", "ownership_duration_years", ...],
  "target_classes": ["Low", "Medium", "High", "Critical"]
}
```

### Single Prediction

#### POST /predict

Predict risk for a single land parcel.

**Request Body:**
```json
{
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
```

**Response:**
```json
{
  "risk_level": "Medium",
  "risk_score": 0.45,
  "probabilities": {
    "Low": 0.20,
    "Medium": 0.45,
    "High": 0.30,
    "Critical": 0.05
  },
  "key_risk_factors": [
    {
      "factor": "Urban proximity",
      "impact": 0.15
    }
  ],
  "confidence_score": 0.87,
  "prediction_timestamp": "2025-12-06T10:00:00Z",
  "model_version": "1.0.0"
}
```

### Batch Prediction

#### POST /predict/batch

Predict risks for multiple land parcels.

**Request Body:**
```json
{
  "parcels": [
    {
      "district": "East Khasi Hills",
      "latitude": 25.5788,
      "longitude": 91.8933,
      "area_sqm": 2000,
      "land_use_type": "Residential",
      "soil_type": "Red Loamy",
      "ownership_type": "Individual"
    },
    ...
  ],
  "include_probabilities": true,
  "include_feature_importance": true
}
```

**Response:**
```json
{
  "predictions": [
    {
      "risk_level": "Medium",
      "risk_score": 0.45,
      "probabilities": {
        "Low": 0.20,
        "Medium": 0.45,
        "High": 0.30,
        "Critical": 0.05
      }
    },
    ...
  ],
  "summary": {
    "total_parcels": 100,
    "risk_distribution": {
      "Low": 30,
      "Medium": 40,
      "High": 25,
      "Critical": 5
    },
    "high_risk_percentage": 30.0
  },
  "processing_time_seconds": 1.23
}
```

### Feature Importance

#### GET /explain/features

Get feature importance scores from the model.

**Response:**
```json
{
  "features": [
    {
      "feature": "historical_dispute_count",
      "importance": 0.35
    },
    {
      "feature": "ownership_duration_years",
      "importance": 0.25
    },
    ...
  ],
  "model_name": "LightGBM"
}
```

## Data Models

### LandParcelInput

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| district | string | Yes | District name |
| latitude | float | Yes | Latitude coordinate (24-27) |
| longitude | float | Yes | Longitude coordinate (89-93) |
| area_sqm | float | Yes | Area in square meters |
| land_use_type | enum | Yes | Type of land use |
| soil_type | enum | Yes | Soil type |
| elevation_m | float | No | Elevation in meters |
| slope_deg | float | No | Slope in degrees |
| ownership_type | enum | Yes | Type of ownership |
| ownership_duration_years | integer | No | Ownership duration in years |
| market_value_per_sqm | float | No | Market value per square meter |
| distance_urban_km | float | No | Distance to urban center in km |
| distance_road_km | float | No | Distance to road in km |
| historical_dispute_count | integer | No | Number of historical disputes |
| dispute_type | enum | No | Type of historical dispute |

### RiskPrediction

| Field | Type | Description |
|-------|------|-------------|
| risk_level | enum | Predicted risk level (Low/Medium/High/Critical) |
| risk_score | float | Risk score (0-1) |
| probabilities | object | Probability for each risk level |
| key_risk_factors | array | Top risk factors with impact scores |
| confidence_score | float | Confidence in prediction (0-1) |
| prediction_timestamp | datetime | When prediction was made |
| model_version | string | Version of model used |

## Enums

### LandUseType
- Agricultural
- Residential
- Commercial
- Forest
- Industrial
- Institutional
- Barren
- Water Body

### SoilType
- Red Loamy
- Laterite
- Alluvial
- Forest Soil
- Gravelly
- Clay Loam
- Sandy Loam

### OwnershipType
- Individual
- Family
- Community
- Government
- Joint Family
- Clan
- Tribal Council

### RiskLevel
- Low
- Medium
- High
- Critical

## Error Codes

| Code | Description |
|------|-------------|
| 400 | Bad Request - Invalid input data |
| 401 | Unauthorized - Authentication failed |
| 404 | Not Found - Endpoint not found |
| 429 | Too Many Requests - Rate limit exceeded |
| 500 | Internal Server Error - Server error |
| 503 | Service Unavailable - Model not loaded |

## Rate Limiting

- Single predictions: 10 requests per second
- Batch predictions: 1 request per second
- Maximum 1000 parcels per batch request

## Interactive Documentation

Access interactive API documentation:
- Swagger UI: `{base_url}/docs`
- ReDoc: `{base_url}/redoc`