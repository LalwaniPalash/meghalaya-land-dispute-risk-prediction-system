#!/usr/bin/env python3
"""
Script to train ML models for land dispute risk prediction.
"""

import os
import sys
import argparse
import logging
import json
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Import ML libraries
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import lightgbm as lgb

# Local imports
from utils.config import get_config
from data.preprocessor import LandDisputeDataPreprocessor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trainer class for ML models."""

    def __init__(self, config: Any):
        """Initialize the trainer."""
        self.config = config
        self.models = {}
        self.model_metrics = {}
        self.best_model = None
        self.best_model_name = None

    def create_models(self) -> Dict[str, Any]:
        """Create model instances with configurations."""
        models = {}

        # Random Forest
        rf_config = getattr(self.config.ml.models, 'random_forest', None)
        models['random_forest'] = RandomForestClassifier(
            n_estimators=getattr(rf_config, 'n_estimators', 100),
            max_depth=getattr(rf_config, 'max_depth', 20),
            min_samples_split=getattr(rf_config, 'min_samples_split', 5),
            min_samples_leaf=getattr(rf_config, 'min_samples_leaf', 2),
            random_state=getattr(rf_config, 'random_state', 42),
            n_jobs=1
        )

        # XGBoost
        xgb_config = getattr(self.config.ml.models, 'xgboost', None)
        models['xgboost'] = xgb.XGBClassifier(
            n_estimators=getattr(xgb_config, 'n_estimators', 200),
            max_depth=getattr(xgb_config, 'max_depth', 6),
            learning_rate=getattr(xgb_config, 'learning_rate', 0.1),
            subsample=getattr(xgb_config, 'subsample', 0.8),
            colsample_bytree=getattr(xgb_config, 'colsample_bytree', 0.8),
            random_state=getattr(xgb_config, 'random_state', 42),
            eval_metric='mlogloss',
            use_label_encoder=False
        )

        # LightGBM
        lgb_config = getattr(self.config.ml.models, 'lightgbm', None)
        models['lightgbm'] = lgb.LGBMClassifier(
            n_estimators=getattr(lgb_config, 'n_estimators', 200),
            max_depth=getattr(lgb_config, 'max_depth', 6),
            learning_rate=getattr(lgb_config, 'learning_rate', 0.1),
            num_leaves=getattr(lgb_config, 'num_leaves', 31),
            random_state=getattr(lgb_config, 'random_state', 42),
            verbose=-1
        )

        # Logistic Regression (baseline)
        models['logistic_regression'] = LogisticRegression(
            random_state=42,
            max_iter=1000,
            n_jobs=1
        )

        return models

    def train_model(self, model_name: str, model: Any,
                    X_train: pd.DataFrame, y_train: pd.Series,
                    X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
        """
        Train a single model and evaluate on validation set.

        Args:
            model_name: Name of the model
            model: Model instance
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Training {model_name}...")

        # Train the model
        model.fit(X_train, y_train)

        # Predict on validation set
        y_val_pred = model.predict(X_val)
        y_val_proba = None

        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            y_val_proba = model.predict_proba(X_val)

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_val, y_val_pred),
            'cv_score': np.mean(cross_val_score(
                model, X_train, y_train, cv=3, scoring='accuracy', n_jobs=1
            ))
        }

        # Generate classification report
        report = classification_report(
            y_val, y_val_pred,
            target_names=['Low', 'Medium', 'High', 'Critical'],
            output_dict=True
        )
        metrics['classification_report'] = report

        # Feature importance (if available)
        if hasattr(model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            metrics['feature_importance'] = feature_importance.head(10).to_dict('records')

        logger.info(f"{model_name} - Validation Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"{model_name} - CV Score: {metrics['cv_score']:.4f}")

        return metrics

    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Dict]:
        """
        Train all models and evaluate.

        Returns:
            Dictionary of model metrics
        """
        # Store feature columns
        self.feature_columns = list(X_train.columns)

        # Create models
        self.models = self.create_models()

        # Train each model
        for model_name, model in self.models.items():
            self.model_metrics[model_name] = self.train_model(
                model_name, model, X_train, y_train, X_val, y_val
            )

        # Find best model based on validation accuracy
        best_score = 0
        for model_name, metrics in self.model_metrics.items():
            if metrics['accuracy'] > best_score:
                best_score = metrics['accuracy']
                self.best_model_name = model_name
                self.best_model = self.models[model_name]

        logger.info(f"Best model: {self.best_model_name} with accuracy: {best_score:.4f}")

        return self.model_metrics

    def evaluate_on_test(self, X_test: pd.DataFrame, y_test: pd.Series):
        """
        Evaluate the best model on test set.

        Args:
            X_test: Test features
            y_test: Test target
        """
        if self.best_model is None:
            logger.error("No model trained yet")
            return

        logger.info(f"Evaluating best model ({self.best_model_name}) on test set...")

        # Predict on test set
        y_test_pred = self.best_model.predict(X_test)

        # Calculate test accuracy
        test_accuracy = accuracy_score(y_test, y_test_pred)
        logger.info(f"Test Accuracy: {test_accuracy:.4f}")

        # Generate classification report
        test_report = classification_report(
            y_test, y_test_pred,
            target_names=['Low', 'Medium', 'High', 'Critical']
        )
        logger.info(f"\nTest Classification Report:\n{test_report}")

        # Confusion matrix
        cm = confusion_matrix(y_test, y_test_pred)
        logger.info(f"Confusion Matrix:\n{cm}")

        return {
            'test_accuracy': test_accuracy,
            'classification_report': test_report,
            'confusion_matrix': cm.tolist()
        }

    def save_models(self, output_dir: Path):
        """
        Save all trained models.

        Args:
            output_dir: Directory to save models
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save each model
        for model_name, model in self.models.items():
            model_path = output_dir / f"{model_name}.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} to {model_path}")

        # Save best model separately
        if self.best_model:
            best_model_path = output_dir / "best_model.pkl"
            joblib.dump(self.best_model, best_model_path)
            logger.info(f"Saved best model ({self.best_model_name}) to {best_model_path}")

        # Save model metrics
        metrics_path = output_dir / "model_metrics.json"
        # Convert numpy arrays to lists for JSON serialization
        serializable_metrics = {}
        for model_name, metrics in self.model_metrics.items():
            serializable_metrics[model_name] = {}
            for k, v in metrics.items():
                if k == 'classification_report':
                    serializable_metrics[model_name]['classification_report'] = {
                        str(k2): v2 if isinstance(v2, dict) else v2
                        for k2, v2 in v.items()
                        if not isinstance(v2, np.ndarray)
                    }
                elif k == 'feature_importance' and v is not None:
                    if isinstance(v, pd.DataFrame):
                        serializable_metrics[model_name]['feature_importance'] = v[:10].to_dict('records')
                    elif isinstance(v, list):
                        serializable_metrics[model_name]['feature_importance'] = v[:10]
                elif isinstance(v, np.ndarray):
                    serializable_metrics[model_name][k] = v.tolist()
                elif isinstance(v, np.integer):
                    serializable_metrics[model_name][k] = int(v)
                elif isinstance(v, np.floating):
                    serializable_metrics[model_name][k] = float(v)
                else:
                    serializable_metrics[model_name][k] = v

        with open(metrics_path, 'w') as f:
            json.dump(serializable_metrics, f, indent=2)

        # Save feature names
        feature_names_path = output_dir / "feature_names.json"
        with open(feature_names_path, 'w') as f:
            json.dump(self.feature_columns if hasattr(self, 'feature_columns') else [], f, indent=2)

        logger.info(f"Model artifacts saved to {output_dir}")


def main():
    """Main function to train models."""
    parser = argparse.ArgumentParser(description="Train land dispute risk prediction models")
    parser.add_argument(
        "--data-dir", type=str, default="data/processed",
        help="Directory containing processed data"
    )
    parser.add_argument(
        "--output-dir", type=str, default="models",
        help="Directory to save trained models"
    )
    parser.add_argument(
        "--skip-preprocessing", action="store_true",
        help="Skip preprocessing if data is already prepared"
    )

    args = parser.parse_args()

    # Load configuration
    config = get_config()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load or preprocess data
    if args.skip_preprocessing:
        logger.info("Loading preprocessed data...")
        X_train = pd.read_csv(Path(args.data_dir) / "X_train.csv")
        X_val = pd.read_csv(Path(args.data_dir) / "X_val.csv")
        X_test = pd.read_csv(Path(args.data_dir) / "X_test.csv")
        y_train = pd.read_csv(Path(args.data_dir) / "y_train.csv").iloc[:, 0]
        y_val = pd.read_csv(Path(args.data_dir) / "y_val.csv").iloc[:, 0]
        y_test = pd.read_csv(Path(args.data_dir) / "y_test.csv").iloc[:, 0]
    else:
        logger.info("Running preprocessing pipeline...")
        # Find raw data file
        raw_data_path = Path("data/synthetic/land_records_synthetic.csv")
        if not raw_data_path.exists():
            raw_data_path = Path(args.data_dir).parent / "synthetic" / "land_records_synthetic.csv"

        # Initialize preprocessor
        preprocessor = LandDisputeDataPreprocessor()

        # Run preprocessing
        result = preprocessor.preprocess_pipeline(
            str(raw_data_path),
            test_size=0.2,
            validation_size=0.2
        )

        # Extract data
        X_train = result['X_train']
        X_val = result['X_val']
        X_test = result['X_test']
        y_train = result['y_train']
        y_val = result['y_val']
        y_test = result['y_test']

        # Save preprocessor
        preprocessor.save_preprocessor(output_dir / "preprocessor.pkl")

    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Validation data shape: {X_val.shape}")
    logger.info(f"Test data shape: {X_test.shape}")

    # Initialize trainer
    trainer = ModelTrainer(config)

    # Train models
    logger.info("Training models...")
    model_metrics = trainer.train_all_models(X_train, y_train, X_val, y_val)

    # Evaluate on test set
    test_results = trainer.evaluate_on_test(X_test, y_test)

    # Save models
    trainer.save_models(output_dir)

    # Save test results
    with open(output_dir / "test_results.json", 'w') as f:
        json.dump(test_results, f, indent=2)

    # Print summary
    print("\n" + "="*50)
    print("MODEL TRAINING SUMMARY")
    print("="*50)
    print(f"Best model: {trainer.best_model_name}")
    print(f"Test accuracy: {test_results['test_accuracy']:.4f}")

    print("\nModel validation accuracies:")
    for model_name, metrics in model_metrics.items():
        print(f"  {model_name}: {metrics['accuracy']:.4f}")

    print("\nTraining complete!")


if __name__ == "__main__":
    main()