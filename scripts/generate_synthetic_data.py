#!/usr/bin/env python3
"""
Script to generate synthetic land dispute data for Meghalaya.
This creates realistic training data that reflects the unique characteristics
of land ownership and disputes in Meghalaya.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple, Dict, Any
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.config import get_config


class MeghalayaDataGenerator:
    """Generates synthetic land dispute data for Meghalaya."""

    def __init__(self, config: Any, n_samples: int = 10000):
        """Initialize the data generator."""
        self.config = config
        self.n_samples = n_samples
        self.random_state = config.data.get('synthetic', {}).get('random_state', 42)
        np.random.seed(self.random_state)

        # Meghalaya specific data
        self.districts = config.geography.get('meghalaya', {}).get('districts', [
            'East Khasi Hills', 'West Khasi Hills', 'South West Khasi Hills',
            'Ri Bhoi', 'East Jaintia Hills', 'West Jaintia Hills',
            'East Garo Hills', 'West Garo Hills', 'South Garo Hills',
            'North Garo Hills', 'South West Garo Hills'
        ])
        self.land_use_types = [
            "Agricultural", "Residential", "Commercial", "Forest",
            "Industrial", "Institutional", "Barren", "Water Body"
        ]
        self.soil_types = [
            "Red Loamy", "Laterite", "Alluvial", "Forest Soil",
            "Gravelly", "Clay Loam", "Sandy Loam"
        ]
        self.ownership_types = [
            "Individual", "Family", "Community", "Government",
            "Joint Family", "Clan", "Tribal Council"
        ]
        self.dispute_types = [
            "Boundary Dispute", "Title Dispute", "Inheritance Dispute",
            "Possession Dispute", "Tenancy Dispute", "Mortgage Dispute"
        ]

    def generate_basic_land_data(self) -> pd.DataFrame:
        """Generate basic land parcel information."""
        # Geographic coordinates within Meghalaya bounds
        bounds = self.config.geography.get('meghalaya', {}).get('bounds', {
            'north': 26.1, 'south': 24.8, 'east': 92.9, 'west': 89.8
        })

        data = {
            # Unique identifiers
            'parcel_id': [f"ML-{i:06d}" for i in range(self.n_samples)],

            # Location data
            'district': np.random.choice(self.districts, self.n_samples),
            'latitude': np.random.uniform(
                bounds['south'], bounds['north'], self.n_samples
            ),
            'longitude': np.random.uniform(
                bounds['west'], bounds['east'], self.n_samples
            ),

            # Land characteristics
            'area_sqm': np.random.lognormal(
                mean=np.log(2000), sigma=1, size=self.n_samples
            ).astype(int),
            'land_use_type': np.random.choice(
                self.land_use_types, self.n_samples, p=[0.4, 0.25, 0.1, 0.1, 0.05, 0.05, 0.03, 0.02]
            ),
            'soil_type': np.random.choice(self.soil_types, self.n_samples),

            # Topographic features
            'elevation_m': np.random.normal(1000, 300, self.n_samples).astype(int),
            'slope_deg': np.random.gamma(2, 15, self.n_samples).round(2),

            # Ownership information
            'ownership_type': np.random.choice(
                self.ownership_types, self.n_samples, p=[0.3, 0.25, 0.2, 0.1, 0.1, 0.03, 0.02]
            ),
            'ownership_duration_years': np.random.exponential(
                scale=20, size=self.n_samples
            ).astype(int),

            # Market value
            'market_value_per_sqm': np.random.lognormal(
                mean=np.log(500), sigma=0.5, size=self.n_samples
            ).round(2),
        }

        df = pd.DataFrame(data)

        # Add derived features
        df['total_market_value'] = df['area_sqm'] * df['market_value_per_sqm']
        df['price_per_acre'] = df['total_market_value'] / (df['area_sqm'] / 4046.86)

        return df

    def calculate_distance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate distance-based features."""
        # Urban centers in Meghalaya (approximate coordinates)
        urban_centers = {
            'Shillong': (25.5788, 91.8933),
            'Tura': (25.5116, 90.2205),
            'Nongstoin': (25.5186, 91.2562),
            'Jowai': (25.2787, 92.0368),
            'Baghmara': (25.2000, 90.6500)
        }

        # Calculate distances to urban centers
        min_distances = []
        for _, row in df.iterrows():
            distances = []
            for city, (lat, lng) in urban_centers.items():
                dist = self.haversine_distance(
                    row['latitude'], row['longitude'], lat, lng
                )
                distances.append(dist)
            min_distances.append(min(distances))

        df['distance_urban_km'] = min_distances

        # Simulate distance to nearest road (within 0.1 to 10 km)
        df['distance_road_km'] = np.random.exponential(2, self.n_samples).clip(0.1, 20)

        # Simulate distance to forest areas
        df['distance_forest_km'] = np.random.exponential(3, self.n_samples).clip(0.5, 30)

        # Simulate distance to water bodies
        df['distance_water_km'] = np.random.exponential(5, self.n_samples).clip(1, 50)

        # Simulate distance to mineral deposits
        df['distance_mineral_km'] = np.random.exponential(10, self.n_samples).clip(2, 100)

        return df

    def generate_socioeconomic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate socio-economic features."""
        # Population density (per sq km) - higher near urban areas
        df['population_density'] = 1000 / (1 + df['distance_urban_km']) + np.random.normal(0, 50, self.n_samples)
        df['population_density'] = df['population_density'].clip(10, 5000)

        # Development index (0-1) - based on multiple factors
        development_score = (
            1 / (1 + df['distance_road_km'] / 5) * 0.3 +
            1 / (1 + df['distance_urban_km'] / 10) * 0.3 +
            (df['market_value_per_sqm'] / df['market_value_per_sqm'].mean()) * 0.2 +
            (1 / (1 + df['distance_forest_km'] / 20)) * 0.2
        )
        df['development_index'] = development_score.clip(0, 1)

        # Infrastructure access score
        df['infrastructure_access'] = (
            1 / (1 + df['distance_road_km'] / 2) * 0.4 +
            df['development_index'] * 0.6
        ).clip(0, 1)

        return df

    def generate_historical_dispute_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate historical dispute records."""
        # Calculate dispute probability based on various factors
        dispute_factors = {
            'ownership_stability': 1 / (1 + df['ownership_duration_years'] / 10),
            'boundary_risk': (df['area_sqm'] > 10000).astype(float) * 0.3 + 0.2,
            'value_pressure': df['market_value_per_sqm'] / df['market_value_per_sqm'].max(),
            'development_pressure': df['development_index'] * 0.5,
            'ownership_complexity': df['ownership_type'].map({
                'Individual': 0.1, 'Family': 0.2, 'Community': 0.4,
                'Government': 0.1, 'Joint Family': 0.3, 'Clan': 0.5, 'Tribal Council': 0.4
            }).fillna(0.2)
        }

        # Combine factors
        df['dispute_probability_raw'] = (
            dispute_factors['ownership_stability'] * 0.3 +
            dispute_factors['boundary_risk'] * 0.2 +
            dispute_factors['value_pressure'] * 0.2 +
            dispute_factors['development_pressure'] * 0.15 +
            dispute_factors['ownership_complexity'] * 0.15
        )

        # Add noise
        noise = np.random.normal(0, 0.1, self.n_samples)
        df['dispute_probability_raw'] = (df['dispute_probability_raw'] + noise).clip(0, 1)

        # Generate historical dispute count
        df['historical_dispute_count'] = np.random.poisson(
            df['dispute_probability_raw'] * 3, self.n_samples
        )

        # Generate last dispute date (if any)
        df['last_dispute_days_ago'] = np.where(
            df['historical_dispute_count'] > 0,
            np.random.exponential(365 * 3, self.n_samples),
            np.inf
        )

        # Calculate dispute history score
        df['dispute_history_score'] = (
            df['historical_dispute_count'] * 0.5 +
            np.exp(-df['last_dispute_days_ago'] / 365) * 0.5
        ).clip(0, 1)

        return df

    def generate_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate the target dispute risk variable."""
        # Final risk calculation combining all factors
        risk_score = (
            df['dispute_probability_raw'] * 0.4 +
            df['dispute_history_score'] * 0.3 +
            (df['area_sqm'] > 5000).astype(float) * 0.1 +
            (df['ownership_type'] == 'Community').astype(float) * 0.1 +
            df['development_index'] * 0.1
        )

        # Add some randomness
        risk_score += np.random.normal(0, 0.1, self.n_samples)
        risk_score = risk_score.clip(0, 1)

        # Convert to risk levels
        df['risk_score'] = risk_score

        # Risk levels based on thresholds
        conditions = [
            df['risk_score'] <= 0.2,
            df['risk_score'] <= 0.4,
            df['risk_score'] <= 0.7,
            df['risk_score'] > 0.7
        ]
        choices = [0, 1, 2, 3]  # Low, Medium, High, Critical

        df['risk_level'] = np.select(conditions, choices)
        df['risk_label'] = df['risk_level'].map({
            0: 'Low', 1: 'Medium', 2: 'High', 3: 'Critical'
        })

        return df

    def generate_dispute_details(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate detailed dispute information for high-risk parcels."""
        # Select parcels with disputes (medium risk and above)
        dispute_mask = df['risk_level'] >= 1
        n_disputes = dispute_mask.sum()

        if n_disputes == 0:
            return df

        dispute_data = df[dispute_mask].copy()

        # Generate dispute type
        dispute_data['dispute_type'] = np.random.choice(
            self.dispute_types, n_disputes,
            p=[0.35, 0.25, 0.15, 0.1, 0.1, 0.05]
        )

        # Generate dispute dates
        start_dates = []
        for _ in range(n_disputes):
            days_ago = np.random.exponential(365 * 2)
            start_date = datetime.now() - timedelta(days=days_ago)
            start_dates.append(start_date)

        dispute_data['dispute_start_date'] = start_dates

        # Generate resolution status and dates
        resolved = np.random.choice([True, False], n_disputes, p=[0.6, 0.4])
        dispute_data['dispute_resolved'] = resolved

        resolution_dates = []
        for is_resolved, start_date in zip(resolved, start_dates):
            if is_resolved:
                resolution_days = np.random.exponential(180)
                resolution_date = start_date + timedelta(days=resolution_days)
                resolution_dates.append(resolution_date)
            else:
                resolution_dates.append(None)

        dispute_data['dispute_resolution_date'] = resolution_dates

        # Dispute duration
        dispute_data['dispute_duration_days'] = [
            (end - start).days if end is not None else (datetime.now() - start).days
            for start, end in zip(start_dates, resolution_dates)
        ]

        # Map back to main dataframe
        df.loc[dispute_mask, 'dispute_type'] = dispute_data['dispute_type'].values
        df.loc[dispute_mask, 'dispute_start_date'] = dispute_data['dispute_start_date'].values
        df.loc[dispute_mask, 'dispute_resolved'] = dispute_data['dispute_resolved'].values
        df.loc[dispute_mask, 'dispute_resolution_date'] = dispute_data['dispute_resolution_date'].values
        df.loc[dispute_mask, 'dispute_duration_days'] = dispute_data['dispute_duration_days'].values

        return df

    def haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate haversine distance between two points in kilometers."""
        R = 6371  # Earth radius in km

        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))

        return R * c

    def save_data(self, df: pd.DataFrame, output_dir: Path):
        """Save the generated data."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save main dataset
        main_file = output_dir / "land_records_synthetic.csv"
        df.to_csv(main_file, index=False)
        print(f"Saved {len(df)} records to {main_file}")

        # Save feature list
        feature_list = {
            'categorical_features': [
                'district', 'land_use_type', 'soil_type', 'ownership_type',
                'dispute_type', 'risk_label'
            ],
            'numerical_features': [
                'area_sqm', 'elevation_m', 'slope_deg',
                'ownership_duration_years', 'market_value_per_sqm',
                'total_market_value', 'price_per_acre', 'distance_urban_km',
                'distance_road_km', 'distance_forest_km', 'distance_water_km',
                'distance_mineral_km', 'population_density', 'development_index',
                'infrastructure_access', 'historical_dispute_count',
                'dispute_probability_raw', 'dispute_history_score',
                'risk_score'
            ],
            'target': 'risk_level'
        }

        with open(output_dir / "features.json", 'w') as f:
            json.dump(feature_list, f, indent=2)

        # Save data statistics
        stats = {
            'total_records': len(df),
            'risk_distribution': df['risk_label'].value_counts().to_dict(),
            'district_distribution': df['district'].value_counts().to_dict(),
            'average_area_acres': (df['area_sqm'] / 4046.86).mean(),
            'average_market_value': df['total_market_value'].mean(),
            'dispute_rate': (df['risk_level'] >= 1).mean(),
            'resolution_rate': df[df['risk_level'] >= 1]['dispute_resolved'].mean() if (df['risk_level'] >= 1).any() else 0
        }

        with open(output_dir / "data_statistics.json", 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"Data statistics saved to {output_dir / 'data_statistics.json'}")

    def generate(self) -> pd.DataFrame:
        """Generate the complete synthetic dataset."""
        print(f"Generating {self.n_samples} synthetic land records...")

        # Generate base data
        df = self.generate_basic_land_data()

        # Add distance features
        df = self.calculate_distance_features(df)

        # Add socio-economic features
        df = self.generate_socioeconomic_features(df)

        # Generate historical dispute data
        df = self.generate_historical_dispute_data(df)

        # Generate target variable
        df = self.generate_target_variable(df)

        # Generate dispute details
        df = self.generate_dispute_details(df)

        # Reorder columns
        column_order = [
            'parcel_id', 'district', 'latitude', 'longitude',
            'area_sqm', 'land_use_type', 'soil_type', 'elevation_m', 'slope_deg',
            'ownership_type', 'ownership_duration_years',
            'market_value_per_sqm', 'total_market_value', 'price_per_acre',
            'distance_urban_km', 'distance_road_km', 'distance_forest_km',
            'distance_water_km', 'distance_mineral_km',
            'population_density', 'development_index', 'infrastructure_access',
            'historical_dispute_count', 'last_dispute_days_ago',
            'dispute_history_score', 'dispute_probability_raw',
            'risk_score', 'risk_level', 'risk_label',
            'dispute_type', 'dispute_start_date', 'dispute_resolved',
            'dispute_resolution_date', 'dispute_duration_days'
        ]

        df = df.reindex(columns=column_order)

        return df


def main():
    """Main function to generate synthetic data."""
    parser = argparse.ArgumentParser(description="Generate synthetic land dispute data for Meghalaya")
    parser.add_argument(
        "--n-samples", type=int, default=10000,
        help="Number of records to generate"
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/synthetic",
        help="Output directory for generated data"
    )
    parser.add_argument(
        "--config-file", type=str, default=None,
        help="Path to configuration file"
    )

    args = parser.parse_args()

    # Load configuration
    config = get_config()

    # Override sample size if provided
    if args.n_samples:
        n_samples = args.n_samples
    else:
        n_samples = config.data.get('synthetic', {}).get('n_samples', 10000)

    # Generate data
    generator = MeghalayaDataGenerator(config, n_samples)
    df = generator.generate()

    # Save data
    output_dir = Path(args.output_dir)
    generator.save_data(df, output_dir)

    # Print summary
    print("\n" + "="*50)
    print("SYNTHETIC DATA GENERATION SUMMARY")
    print("="*50)
    print(f"Total records generated: {len(df)}")
    print(f"\nRisk level distribution:")
    print(df['risk_label'].value_counts().to_string())
    print(f"\nDistrict distribution:")
    print(df['district'].value_counts().to_string())
    print("\nData saved successfully!")


if __name__ == "__main__":
    main()