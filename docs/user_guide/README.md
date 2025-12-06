# User Guide

## Table of Contents

1. [Overview](#overview)
2. [Getting Started](#getting-started)
3. [API Documentation](#api-documentation)
4. [Making Predictions](#making-predictions)
5. [Understanding the Results](#understanding-the-results)
6. [Examples](#examples)
7. [Best Practices](#best-practices)
8. [Troubleshooting](#troubleshooting)

## Overview

The Meghalaya Land Dispute Risk Prediction API provides machine learning-powered predictions of land-related dispute risks in Meghalaya, India. The system analyzes various factors including land characteristics, ownership patterns, geographic location, and historical data to assess the likelihood of disputes.

### Key Features

- **Risk Prediction**: Predicts dispute risk levels (Low, Medium, High, Critical)
- **Batch Processing**: Supports multiple predictions in a single request
- **Feature Importance**: Provides insights into key risk factors
- **Real-time Processing**: Fast response times for individual predictions
- **RESTful API**: Clean, well-documented API endpoints

## Getting Started

### Prerequisites

- Python 3.9+ (for local development)
- API client or programming language that can make HTTP requests
- Internet connection (for cloud deployment)

### Accessing the API

The API is available at: `https://api.meghalaya-land-dispute.com/v1`

For local development:
`http://localhost:8000`

### Authentication

Currently, the API operates without authentication for development purposes. Production deployment will include API key-based authentication.

## API Documentation

### Interactive Documentation

Access the interactive API documentation at:
- **Swagger UI**: `{base_url}/docs`
- **ReDoc**: `{base_url}/redoc`

### Base URL

- Production: `https://api.meghalaya-land-dispute.com/v1`
- Development: `http://localhost:8000`

### Health Check

Check if the API is running:

```bash
GET /health
```

Response:
```json
{
  "status": "healthy",
  "timestamp": "2025-12-06T10:00:00Z",
  "model_loaded": true,
  "version": "1.0.0"
}
```

## Making Predictions

### Single Prediction

Make a prediction for a single land parcel:

```http
POST /predict
Content-Type: application/json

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

Response:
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

Predict for multiple land parcels:

```http
POST /predict/batch
Content-Type: application/json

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
    {
      "district": "West Garo Hills",
      "latitude": 25.5116,
      "longitude": 90.2205,
      "area_sqm": 5000,
      "land_use_type": "Agricultural",
      "soil_type": "Laterite",
      "ownership_type": "Family"
    }
  ],
  "include_probabilities": true,
  "include_feature_importance": true
}
```

Response:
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
    {
      "risk_level": "Low",
      "risk_score": 0.15,
      "probabilities": {
        "Low": 0.70,
        "Medium": 0.25,
        "High": 0.05,
        "Critical": 0.00
      }
    }
  ],
  "summary": {
    "total_parcels": 2,
    "risk_distribution": {
      "Low": 1,
      "Medium": 1,
      "High": 0,
      "Critical": 0
    },
    "high_risk_percentage": 0.0
  },
  "processing_time_seconds": 0.15
}
```

## Understanding the Results

### Risk Levels

The API predicts four risk levels:

1. **Low** (< 20% probability): Minimal dispute risk
2. **Medium** (20-40% probability): Moderate dispute risk
3. **High** (40-70% probability): Significant dispute risk
4. **Critical** (> 70% probability): Very high dispute risk

### Risk Score

A continuous value from 0 to 1 representing the confidence in the prediction. Higher scores indicate higher risk.

### Probabilities

When requested, the API provides probability distributions across all risk levels.

### Key Risk Factors

The system identifies the most influential factors contributing to the risk score:

- **Historical Disputes**: Previous dispute history
- **Ownership Stability**: Duration of current ownership
- **Urban Proximity**: Distance from urban centers
- **Land Use Type**: Type of land use
- **Market Value**: Current market valuation

## Examples

### Python Example

```python
import requests
import json

# API endpoint
url = "http://localhost:8000/predict"

# Sample data
land_parcel = {
    "district": "East Khasi Hills",
    "latitude": 25.5788,
    "longitude": 91.8933,
    "area_sqm": 2000,
    "land_use_type": "Residential",
    "soil_type": "Red Loamy",
    "ownership_type": "Individual",
    "ownership_duration_years": 10,
    "market_value_per_sqm": 1000
}

# Make request
response = requests.post(url, json=land_parcel)
result = response.json()

print(f"Risk Level: {result['risk_level']}")
print(f"Risk Score: {result['risk_score']:.2f}")
```

### JavaScript Example

```javascript
// Sample data
const landParcel = {
    district: "East Khasi Hills",
    latitude: 25.5788,
    longitude: 91.8933,
    area_sqm: 2000,
    land_use_type: "Residential",
    soil_type: "Red Loamy",
    ownership_type: "Individual",
    ownership_duration_years: 10,
    market_value_per_sqm: 1000
};

// Make request
fetch('http://localhost:8000/predict', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify(landParcel)
})
.then(response => response.json())
.then(data => {
    console.log('Risk Level:', data.risk_level);
    console.log('Risk Score:', data.risk_score);
});
```

### cURL Example

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "district": "East Khasi Hills",
       "latitude": 25.5788,
       "longitude": 91.8933,
       "area_sqm": 2000,
       "land_use_type": "Residential",
       "soil_type": "Red Loamy",
       "ownership_type": "Individual",
       "ownership_duration_years": 10,
       "market_value_per_sqm": 1000
     }'
```

## Best Practices

### Data Quality

1. **Accurate Coordinates**: Provide precise GPS coordinates
2. **Complete Information**: Fill as many fields as possible for better accuracy
3. **Current Data**: Use the most recent land information
4. **Consistent Units**: Ensure all measurements are in correct units

### Usage Guidelines

1. **Batch Processing**: Use batch endpoints for multiple predictions to improve efficiency
2. **Error Handling**: Implement proper error handling in your application
3. **Rate Limiting**: Respect API rate limits (if applicable)
4. **Caching**: Cache results when appropriate to reduce API calls

### Interpretation

1. **Context**: Consider local context when interpreting results
2. **Consultation**: Use predictions as one factor in decision-making
3. **Verification**: Verify high-risk predictions with additional due diligence
4. **Monitoring**: Regularly monitor and update land information

## Troubleshooting

### Common Issues

#### 1. Invalid Input Data

**Problem**: API returns validation errors

**Solution**:
- Check all required fields are present
- Ensure latitude is between 24.0 and 27.0
- Ensure longitude is between 89.0 and 93.0
- Verify area is positive

#### 2. Service Unavailable

**Problem**: API returns 503 Service Unavailable

**Solution**:
- Check the health endpoint: `/health`
- Verify the model is loaded
- Contact support if the issue persists

#### 3. Slow Response Times

**Problem**: API responses are slow

**Solution**:
- Use batch processing for multiple requests
- Reduce the number of requested features
- Check your network connection

#### 4. Unexpected Results

**Problem**: Predictions don't match expectations

**Solution**:
- Review input data for accuracy
- Check feature importance via `/explain/features`
- Consider local factors not captured in the model
- Provide feedback to help improve the model

### Error Codes

- **400 Bad Request**: Invalid input data
- **401 Unauthorized**: Authentication failed (future feature)
- **404 Not Found**: Endpoint not found
- **429 Too Many Requests**: Rate limit exceeded (future feature)
- **500 Internal Server Error**: Server error
- **503 Service Unavailable**: Service temporarily unavailable

### Getting Help

- **API Documentation**: Available at `/docs` and `/redoc`
- **Email Support**: lalwani.p@nlumeg.ac.in
- **GitHub Issues**: Report bugs at https://github.com/LalwaniPalash/meghalaya-land-dispute-risk-prediction-system/issues
- **Community Forum**: Join discussions at https://forum.meghalaya-land-dispute.com

### Feedback

We welcome feedback to improve the API:

- **Model Performance**: Report cases where predictions seem inaccurate
- **Feature Requests**: Suggest new features or improvements
- **Documentation**: Help us improve documentation clarity
- **Bug Reports**: Report any technical issues

## Version History

- **v1.0.0**: Initial release with basic prediction capabilities
  - Single and batch prediction endpoints
  - Four risk levels (Low, Medium, High, Critical)
  - Feature importance analysis
  - Synthetic data training

## Roadmap

Future planned features:

- **Authentication**: API key-based authentication
- **Advanced Analytics**: Temporal trend analysis
- **Geospatial Visualization**: Interactive maps
- **Model Retraining**: Continuous learning capabilities
- **Additional Languages**: Support for local languages
- **Mobile API**: Optimized endpoints for mobile applications

---

For more information, visit our website at https://meghalaya-land-dispute.com