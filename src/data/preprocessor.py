"""
Data preprocessing module for the Meghalaya Land Dispute Risk Prediction System.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional, Any
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


class LandDisputeDataPreprocessor:
    """
    Preprocessor for land dispute data.

    This class handles:
    - Data cleaning and validation
    - Feature engineering
    - Encoding categorical variables
    - Scaling numerical features
    - Train-test split
    """

    def __init__(self):
        """Initialize the preprocessor."""
        self.scalers = {}
        self.encoders = {}
        self.feature_columns = []
        self.target_column = "risk_level"
        self.categorical_features = [
            'district', 'land_use_type', 'soil_type', 'ownership_type',
            'dispute_type'
        ]
        self.numerical_features = [
            'area_sqm', 'elevation_m', 'slope_deg',
            'ownership_duration_years', 'market_value_per_sqm',
            'total_market_value', 'price_per_acre', 'distance_urban_km',
            'distance_road_km', 'distance_forest_km', 'distance_water_km',
            'distance_mineral_km', 'population_density', 'development_index',
            'infrastructure_access', 'historical_dispute_count'
        ]
        # excluded: dispute_history_score, dispute_probability_raw, risk_score
        # these are the literal weighted inputs used to construct risk_level
        # (the target) in generate_synthetic_data.py — including them is label
        # leakage, not a feature. historical_dispute_count stays: it's a
        # Poisson-sampled downstream draw, one step removed from the label
        # construction, analogous to a real observable record.
        self.exclude_features = [
            'parcel_id', 'latitude', 'longitude', 'risk_label',
            'last_dispute_days_ago', 'dispute_start_date',
            'dispute_resolved', 'dispute_resolution_date',
            'dispute_duration_days'
        ]

    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            file_path: Path to the CSV file

        Returns:
            Loaded DataFrame
        """
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        logger.info(f"Loaded {len(df)} records")
        return df

    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate data quality and handle missing values.

        Args:
            df: Input DataFrame

        Returns:
            Validated and cleaned DataFrame
        """
        logger.info("Validating data...")

        # Check for required columns
        required_columns = self.categorical_features + self.numerical_features + [self.target_column]
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            logger.warning(f"Missing columns: {missing_columns}")

        # Handle missing values
        # For numerical features: fill with median
        for feature in self.numerical_features:
            if feature in df.columns:
                median_value = df[feature].median()
                df[feature] = df[feature].fillna(median_value)

        # For categorical features: fill with mode or 'Unknown'
        for feature in self.categorical_features:
            if feature in df.columns:
                if df[feature].isnull().sum() > 0:
                    mode_value = df[feature].mode().iloc[0] if not df[feature].mode().empty else 'Unknown'
                    df[feature] = df[feature].fillna(mode_value)

        # Handle missing target values
        if self.target_column in df.columns:
            df = df.dropna(subset=[self.target_column])

        # Remove duplicates
        initial_count = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_count:
            logger.info(f"Removed {initial_count - len(df)} duplicate records")

        logger.info(f"Data validation complete. {len(df)} records remain.")
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer additional features.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        logger.info("Engineering features...")

        # Make a copy to avoid SettingWithCopyWarning
        df = df.copy()

        # Land use density (area in acres)
        df['land_area_acres'] = df['area_sqm'] / 4046.86

        # Value per area ratio
        df['value_density'] = df['total_market_value'] / df['area_sqm']

        # Ownership stability score (inverse of duration, capped)
        df['ownership_stability_score'] = 1 / (1 + df['ownership_duration_years'] / 20)

        # Location score (inverse of distances, weighted)
        df['location_score'] = (
            1 / (1 + df['distance_urban_km'] / 10) * 0.4 +
            1 / (1 + df['distance_road_km'] / 5) * 0.3 +
            1 / (1 + df['distance_forest_km'] / 20) * 0.3
        )

        # Development pressure (combination of multiple factors)
        df['development_pressure'] = (
            df['development_index'] * 0.5 +
            df['population_density'] / df['population_density'].max() * 0.3 +
            df['infrastructure_access'] * 0.2
        )

        # Risk composite score (if not already present)
        if 'risk_composite' not in df.columns and 'risk_score' in df.columns:
            df['risk_composite'] = df['risk_score']

        # Update feature lists
        new_features = [
            'land_area_acres', 'value_density', 'ownership_stability_score',
            'location_score', 'development_pressure'
        ]
        self.numerical_features.extend(new_features)

        logger.info(f"Engineered {len(new_features)} new features")
        return df

    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features using Label Encoding.

        Args:
            df: Input DataFrame
            fit: Whether to fit the encoders or use existing ones

        Returns:
            DataFrame with encoded categorical features
        """
        logger.info("Encoding categorical features...")

        df = df.copy()

        for feature in self.categorical_features:
            if feature in df.columns:
                if fit:
                    encoder = LabelEncoder()
                    # Handle unseen values by using a category for 'Unknown'
                    df[feature] = df[feature].astype(str)
                    df[feature] = encoder.fit_transform(df[feature])
                    self.encoders[feature] = encoder
                else:
                    encoder = self.encoders.get(feature)
                    if encoder:
                        # Handle unseen values
                        df[feature] = df[feature].astype(str)
                        unseen_mask = ~df[feature].isin(encoder.classes_)
                        df.loc[unseen_mask, feature] = encoder.classes_[0]  # Use first class for unknown
                        df[feature] = encoder.transform(df[feature])

        logger.info(f"Encoded {len(self.categorical_features)} categorical features")
        return df

    def scale_numerical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler.

        Args:
            df: Input DataFrame
            fit: Whether to fit the scalers or use existing ones

        Returns:
            DataFrame with scaled numerical features
        """
        logger.info("Scaling numerical features...")

        df = df.copy()

        # Filter numerical features that exist in the dataframe
        features_to_scale = [f for f in self.numerical_features if f in df.columns]

        if fit:
            scaler = StandardScaler()
            df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
            self.scalers['standard'] = scaler
        else:
            scaler = self.scalers.get('standard')
            if scaler:
                df[features_to_scale] = scaler.transform(df[features_to_scale])

        logger.info(f"Scaled {len(features_to_scale)} numerical features")
        return df

    def prepare_features(self, df: pd.DataFrame, fit_encoders: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features for model training.

        Args:
            df: Input DataFrame
            fit_encoders: Whether to fit encoders and scalers

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        logger.info("Preparing features...")

        # Validate data
        df = self.validate_data(df)

        # Engineer features
        df = self.engineer_features(df)

        # Encode categorical features
        df = self.encode_categorical_features(df, fit=fit_encoders)

        # Scale numerical features
        df = self.scale_numerical_features(df, fit=fit_encoders)

        # Select features
        all_features = self.categorical_features + self.numerical_features
        available_features = [f for f in all_features if f in df.columns]
        self.feature_columns = available_features

        # Create feature matrix and target vector
        X = df[self.feature_columns]

        if self.target_column in df.columns:
            y = df[self.target_column]
        else:
            y = None

        logger.info(f"Prepared {len(X)} samples with {len(X.columns)} features")
        return X, y

    def split_data(self, X: pd.DataFrame, y: pd.Series,
                   test_size: float = 0.2,
                   validation_size: float = 0.2,
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
                                                    pd.Series, pd.Series, pd.Series]:
        """
        Split data into train, validation, and test sets.

        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data for test set
            validation_size: Proportion of training data for validation
            random_state: Random seed

        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("Splitting data...")

        # First split: separate test set
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Second split: separate train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=validation_size,
            random_state=random_state,
            stratify=y_train_val
        )

        logger.info(f"Train set: {len(X_train)} samples")
        logger.info(f"Validation set: {len(X_val)} samples")
        logger.info(f"Test set: {len(X_test)} samples")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def preprocess_pipeline(self, file_path: str,
                           test_size: float = 0.2,
                           validation_size: float = 0.2) -> Dict[str, Any]:
        """
        Run the complete preprocessing pipeline.

        Args:
            file_path: Path to the data file
            test_size: Test set proportion
            validation_size: Validation set proportion

        Returns:
            Dictionary with processed data and metadata
        """
        logger.info("Starting preprocessing pipeline...")

        # Load data
        df = self.load_data(file_path)

        # Prepare features
        X, y = self.prepare_features(df, fit_encoders=True)

        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(
            X, y, test_size, validation_size
        )

        # Store dataset info
        dataset_info = {
            'total_samples': len(df),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'features': self.feature_columns,
            'n_features': len(self.feature_columns),
            'target_distribution': y.value_counts().to_dict()
        }

        logger.info("Preprocessing pipeline complete")

        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'dataset_info': dataset_info
        }

    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted encoders and scalers.

        Args:
            df: New data DataFrame

        Returns:
            Transformed DataFrame ready for prediction
        """
        logger.info("Transforming new data...")

        # Validate data
        df = self.validate_data(df)

        # Engineer features
        df = self.engineer_features(df)

        # Encode categorical features using fitted encoders
        df = self.encode_categorical_features(df, fit=False)

        # Scale numerical features using fitted scalers
        df = self.scale_numerical_features(df, fit=False)

        # Select features in the same order as training
        X = df[self.feature_columns]

        logger.info(f"Transformed {len(X)} samples")
        return X

    def save_preprocessor(self, file_path: str):
        """
        Save the preprocessor state to disk.

        Args:
            file_path: Path to save the preprocessor
        """
        import joblib

        preprocessor_state = {
            'scalers': self.scalers,
            'encoders': self.encoders,
            'feature_columns': self.feature_columns,
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features
        }

        joblib.dump(preprocessor_state, file_path)
        logger.info(f"Preprocessor saved to {file_path}")

    def load_preprocessor(self, file_path: str):
        """
        Load the preprocessor state from disk.

        Args:
            file_path: Path to the saved preprocessor
        """
        import joblib

        preprocessor_state = joblib.load(file_path)

        self.scalers = preprocessor_state['scalers']
        self.encoders = preprocessor_state['encoders']
        self.feature_columns = preprocessor_state['feature_columns']
        self.categorical_features = preprocessor_state['categorical_features']
        self.numerical_features = preprocessor_state['numerical_features']

        logger.info(f"Preprocessor loaded from {file_path}")


def main():
    """Main function for testing the preprocessor."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Preprocess land dispute data")
    parser.add_argument(
        "--input", type=str, default="data/synthetic/land_records_synthetic.csv",
        help="Input CSV file path"
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/processed",
        help="Output directory for processed data"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Test set proportion"
    )
    parser.add_argument(
        "--val-size", type=float, default=0.2,
        help="Validation set proportion"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize preprocessor
    preprocessor = LandDisputeDataPreprocessor()

    # Run preprocessing pipeline
    result = preprocessor.preprocess_pipeline(
        args.input,
        test_size=args.test_size,
        validation_size=args.val_size
    )

    # Save processed data
    result['X_train'].to_csv(output_dir / "X_train.csv", index=False)
    result['X_val'].to_csv(output_dir / "X_val.csv", index=False)
    result['X_test'].to_csv(output_dir / "X_test.csv", index=False)
    result['y_train'].to_csv(output_dir / "y_train.csv", index=False)
    result['y_val'].to_csv(output_dir / "y_val.csv", index=False)
    result['y_test'].to_csv(output_dir / "y_test.csv", index=False)

    # Save preprocessor
    preprocessor.save_preprocessor(output_dir / "preprocessor.pkl")

    # Save metadata
    import json
    with open(output_dir / "dataset_info.json", 'w') as f:
        json.dump(result['dataset_info'], f, indent=2)

    print(f"\nPreprocessing complete!")
    print(f"Data saved to: {output_dir}")
    print(f"Dataset info: {result['dataset_info']}")


if __name__ == "__main__":
    main()