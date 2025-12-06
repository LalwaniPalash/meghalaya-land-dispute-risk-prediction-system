"""
Configuration management module for the Meghalaya Land Dispute Risk Prediction System.
"""

import os
import yaml
from typing import Any, Dict, Optional
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class DatabaseConfig:
    """Database configuration."""
    host: str
    port: int
    database: str
    username: str
    password: str
    pool_size: int = 20
    max_overflow: int = 30
    pool_timeout: int = 30
    echo: bool = False

    @property
    def url(self) -> str:
        """Generate database URL."""
        return f"postgresql://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass
class RedisConfig:
    """Redis configuration."""
    host: str
    port: int
    password: Optional[str] = None
    db: int = 0
    max_connections: int = 100

    @property
    def url(self) -> str:
        """Generate Redis URL."""
        auth = f":{self.password}@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"


@dataclass
class ModelConfig:
    """Machine learning model configuration."""
    # Common parameters
    n_estimators: int = 100
    max_depth: int = 20
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    random_state: int = 42
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8

    # LightGBM specific
    num_leaves: int = 31

    # Neural Network specific
    hidden_layers: list = None
    activation: str = "relu"
    dropout_rate: float = 0.3
    epochs: int = 100
    batch_size: int = 32

    def __post_init__(self):
        """Initialize default values for optional parameters."""
        if self.hidden_layers is None:
            self.hidden_layers = [128, 64, 32]


@dataclass
class MLConfig:
    """Machine learning configuration."""
    models: Dict[str, ModelConfig] = field(default_factory=dict)
    features: Dict[str, list] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    hyperparameter_tuning: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskConfig:
    """Risk scoring configuration."""
    levels: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    factor_weights: Dict[str, float] = field(default_factory=dict)


@dataclass
class AppConfig:
    """Application configuration."""
    name: str
    version: str
    debug: bool = False
    log_level: str = "INFO"
    timezone: str = "Asia/Kolkata"


@dataclass
class APIConfig:
    """API configuration."""
    title: str
    description: str
    version: str
    prefix: str = "/api/v1"
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    workers: int = 4


@dataclass
class Config:
    """Main configuration class."""
    app: AppConfig
    api: APIConfig
    database: Dict[str, DatabaseConfig]
    redis: RedisConfig
    ml: MLConfig
    risk: RiskConfig
    data: Dict[str, Any]
    security: Dict[str, Any]
    monitoring: Dict[str, Any]
    performance: Dict[str, Any]
    geography: Dict[str, Any]
    development: Dict[str, Any]


class ConfigLoader:
    """Configuration loader utility."""

    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration loader."""
        if config_path is None:
            # Default config path
            project_root = Path(__file__).parent.parent.parent
            config_path = project_root / "config" / "config.yaml"

        self.config_path = Path(config_path)
        self._config: Optional[Config] = None

    def _substitute_env_vars(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Substitute environment variables in configuration."""
        def substitute(value):
            if isinstance(value, str) and "${" in value:
                # Extract variable name and default value
                start = value.find("${")
                end = value.find("}")
                if start != -1 and end != -1:
                    var_expr = value[start+2:end]
                    if ":" in var_expr:
                        var_name, default_value = var_expr.split(":", 1)
                        return os.getenv(var_name, default_value)
                    else:
                        return os.getenv(var_expr, value)
            return value

        def recursive_substitute(obj):
            if isinstance(obj, dict):
                return {k: recursive_substitute(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [recursive_substitute(item) for item in obj]
            else:
                return substitute(obj)

        return recursive_substitute(config_dict)

    def load_config(self) -> Config:
        """Load configuration from YAML file."""
        if self._config is not None:
            return self._config

        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r') as file:
            config_data = yaml.safe_load(file)

        # Substitute environment variables
        config_data = self._substitute_env_vars(config_data)

        # Parse database configurations
        database_configs = {}
        if 'database' in config_data:
            if 'postgres' in config_data['database']:
                db_data = config_data['database']['postgres']
                database_configs['postgres'] = DatabaseConfig(**db_data)

        # Parse Redis configuration
        redis_config = RedisConfig(**config_data.get('database', {}).get('redis', {}))

        # Parse ML configurations
        ml_config_data = config_data.get('ml', {})
        models = {k: ModelConfig(**v) for k, v in ml_config_data.get('models', {}).items()}
        ml_config = MLConfig(
            models=models,
            features=ml_config_data.get('features', {}),
            training=ml_config_data.get('training', {}),
            hyperparameter_tuning=ml_config_data.get('hyperparameter_tuning', {})
        )

        # Parse risk configuration
        risk_config = RiskConfig(
            levels=config_data.get('risk', {}).get('levels', {}),
            factor_weights=config_data.get('risk', {}).get('factor_weights', {})
        )

        # Create main configuration object
        self._config = Config(
            app=AppConfig(**config_data.get('app', {})),
            api=APIConfig(**config_data.get('api', {})),
            database=database_configs,
            redis=redis_config,
            ml=ml_config,
            risk=risk_config,
            data=config_data.get('data', {}),
            security=config_data.get('security', {}),
            monitoring=config_data.get('monitoring', {}),
            performance=config_data.get('performance', {}),
            geography=config_data.get('geography', {}),
            development=config_data.get('development', {})
        )

        return self._config

    def get_config(self) -> Config:
        """Get configuration (lazy loading)."""
        if self._config is None:
            self.load_config()
        return self._config

    def reload_config(self) -> Config:
        """Reload configuration from file."""
        self._config = None
        return self.load_config()


# Global configuration instance
config_loader = ConfigLoader()

def get_config() -> Config:
    """Get global configuration instance."""
    return config_loader.get_config()

def reload_config() -> Config:
    """Reload global configuration."""
    return config_loader.reload_config()