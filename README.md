# Meghalaya Land Dispute Risk Prediction System

## 📋 Project Overview

This project develops a machine learning system to predict land-related dispute risks in Meghalaya, India. Using synthetic data that reflects the complex socio-cultural and geographic factors unique to Meghalaya's land governance systems, the system aims to provide early warning mechanisms for potential land disputes.

## 🎯 Project Objectives

1. **Predictive Analysis**: Develop ML models to predict land dispute risk scores
2. **Risk Assessment**: Create a comprehensive risk assessment framework
3. **Policy Support**: Provide data-driven insights for policymakers
4. **Transparency**: Enable transparent land governance through risk visualization
5. **Early Intervention**: Support early dispute resolution mechanisms

## 🏗️ System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Layer    │    │  Processing     │    │   ML Models     │
│                 │    │     Layer       │    │                 │
│ • Synthetic Data│───▶│ • Preprocessing │───▶│ • Classification│
│ • External APIs │    │ • Feature Eng.  │    │ • Regression    │
│ • Historical    │    │ • Validation    │    │ • Ensemble      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Storage       │    │   Analytics     │    │   Deployment    │
│                 │    │                 │    │                 │
│ • PostgreSQL    │    │ • Risk Scores   │    │ • FastAPI       │
│ • File System   │    │ • Visualization │    │ • Docker        │
│ • Backups       │    │ • Reporting     │    │ • Monitoring    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🗂️ Project Structure

```
meghalaya-land-dispute-risk/
├── src/                          # Source code
│   ├── data/                     # Data handling modules
│   ├── models/                   # ML model implementations
│   ├── features/                 # Feature engineering
│   ├── visualization/            # Data visualization
│   ├── utils/                    # Utility functions
│   └── api/                      # REST API endpoints
├── tests/                        # Test suite
│   ├── unit/                     # Unit tests
│   └── integration/              # Integration tests
├── docs/                         # Documentation
│   ├── requirements/             # Requirements documentation
│   ├── architecture/             # System architecture
│   ├── user_guide/               # User guides
│   └── api_reference/            # API documentation
├── data/                         # Data directories
│   ├── raw/                      # Raw datasets
│   ├── processed/                # Processed data
│   └── synthetic/                # Synthetic datasets
├── notebooks/                    # Jupyter notebooks
├── config/                       # Configuration files
├── scripts/                      # Utility scripts
└── deployment/                   # Deployment configurations
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- PostgreSQL (optional for production)
- Git

### Installation

1. Clone the repository:
```bash
git clone https://github.com/LalwaniPalash/meghalaya-land-dispute-risk-prediction-system.git
cd meghalaya-land-dispute-risk
```

2. **Always use a virtual environment**:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
# ALWAYS activate venv before working on the project
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Generate synthetic data:
```bash
python scripts/generate_synthetic_data.py
```

5. Train the models:
```bash
python scripts/train_models.py
```

6. Run the API server:
```bash
uvicorn src.api.main:app --reload
```

## 📊 Features

### Core Features
- **Risk Prediction**: Multi-class risk classification (Low, Medium, High, Critical)
- **Feature Importance**: Explainable AI for risk factor analysis
- **Geospatial Analysis**: Location-based risk mapping
- **Temporal Trends**: Time-series analysis of dispute patterns
- **Interactive Dashboard**: Real-time risk monitoring

### ML Models
- Random Forest Classifier
- Gradient Boosting (XGBoost, LightGBM)
- Neural Networks
- Ensemble Models
- Custom ensemble approach optimized for Meghalaya context

### Data Features
- Land ownership patterns
- Historical dispute records
- Geographic and topographic data
- Socio-economic indicators
- Legal and regulatory factors

## 📈 Model Performance

> **Correction (2026-08):** earlier versions of this repo reported 99.4–99.9% accuracy across
> Random Forest, XGBoost, and LightGBM. That was label leakage: three columns used to construct
> the `risk_level` target (`risk_score`, `dispute_probability_raw`, `dispute_history_score`) were
> also left in the training features. The numbers below are from the corrected feature set. See
> [`docs/ml-models/README.md`](docs/ml-models/README.md) for the full writeup.

Best model (Logistic Regression):
- **Test Accuracy**: 70.5%
- **Validation Accuracy**: 69.25%

By class (test set, n=1000): Low 0.71 precision / 0.91 recall, Medium 0.69 / 0.61, High 0.73 /
0.74, **Critical 0.17 / 0.03**. The rare class (3.8% of data) is not solved by this model. That's
the honest open problem, not the headline.

## 🧪 Testing

Run the test suite:
```bash
# Unit tests
pytest tests/unit/

# Integration tests
pytest tests/integration/

# Coverage report
pytest --cov=src tests/
```

## 📚 Documentation

- [Requirements](docs/requirements/README.md)
- [Architecture](docs/architecture/README.md)
- [API Reference](docs/api_reference/README.md)
- [User Guide](docs/user_guide/README.md)

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Meghalaya Land Records Department for insights
- Local communities for cultural context
- Open data initiatives

## 📞 Contact

- Project Maintainer: [Palash Lalwani](mailto:lalwani.p@nlumeg.ac.in)
- Issues: [GitHub Issues](https://github.com/LalwaniPalash/meghalaya-land-dispute-risk-prediction-system/issues)

---

**Note**: This project uses synthetic data for demonstration purposes. Any similarity to real cases is coincidental.