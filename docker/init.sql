-- PostgreSQL initialization script for Meghalaya Land Dispute Risk Prediction System

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create land_records table
CREATE TABLE IF NOT EXISTS land_records (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    parcel_id VARCHAR(50) UNIQUE NOT NULL,
    district VARCHAR(100),
    latitude DECIMAL(10, 8),
    longitude DECIMAL(11, 8),
    area_sqm DECIMAL(12, 2),
    land_use_type VARCHAR(50),
    soil_type VARCHAR(50),
    elevation_m DECIMAL(8, 2),
    slope_deg DECIMAL(5, 2),
    ownership_type VARCHAR(50),
    ownership_duration_years INTEGER,
    market_value_per_sqm DECIMAL(12, 2),
    total_market_value DECIMAL(15, 2),
    price_per_acre DECIMAL(12, 2),
    distance_urban_km DECIMAL(8, 2),
    distance_road_km DECIMAL(8, 2),
    distance_forest_km DECIMAL(8, 2),
    distance_water_km DECIMAL(8, 2),
    distance_mineral_km DECIMAL(8, 2),
    population_density DECIMAL(10, 2),
    development_index DECIMAL(3, 2),
    infrastructure_access DECIMAL(3, 2),
    historical_dispute_count INTEGER DEFAULT 0,
    dispute_history_score DECIMAL(3, 2),
    dispute_probability_raw DECIMAL(3, 2),
    risk_score DECIMAL(3, 2),
    risk_level INTEGER,
    risk_label VARCHAR(20),
    dispute_type VARCHAR(100),
    dispute_start_date TIMESTAMP,
    dispute_resolved BOOLEAN DEFAULT FALSE,
    dispute_resolution_date TIMESTAMP,
    dispute_duration_days INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create prediction_logs table for API usage tracking
CREATE TABLE IF NOT EXISTS prediction_logs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    parcel_id VARCHAR(50),
    risk_level VARCHAR(20),
    risk_score DECIMAL(3, 2),
    request_ip INET,
    user_agent TEXT,
    prediction_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    model_version VARCHAR(20) DEFAULT '1.0.0'
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_land_records_parcel_id ON land_records(parcel_id);
CREATE INDEX IF NOT EXISTS idx_land_records_district ON land_records(district);
CREATE INDEX IF NOT EXISTS idx_land_records_risk_level ON land_records(risk_level);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_timestamp ON prediction_logs(prediction_timestamp);

-- Create user for application (if not using default postgres user)
-- CREATE USER app_user WITH PASSWORD 'secure_password';
-- GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO app_user;
-- GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO app_user;