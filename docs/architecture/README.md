# System Architecture

## 1. High-Level Architecture Overview

The Meghalaya Land Dispute Risk Prediction System follows a modular, microservices-oriented architecture designed for scalability, maintainability, and performance.

```
┌─────────────────────────────────────────────────────────────────┐
│                        Presentation Layer                       │
├─────────────────────┬─────────────────────┬─────────────────────┤
│   Web Dashboard     │   REST API          │   Mobile App        │
│   (React/D3.js)     │   (FastAPI)         │   (Future Scope)    │
└─────────────────────┴─────────────────────┴─────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                        API Gateway                              │
│                   (Authentication, Rate Limiting)               │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Business Logic Layer                          │
├─────────────────────┬─────────────────────┬─────────────────────┤
│   Prediction        │   Analytics         │   Reporting         │
│   Service           │   Service           │   Service           │
└─────────────────────┴─────────────────────┴─────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Machine Learning Layer                       │
├─────────────────────┬─────────────────────┬─────────────────────┤
│   Model Training    │   Model Inference   │   Feature Store     │
│   Pipeline          │   Engine            │   & Registry        │
└─────────────────────┴─────────────────────┴─────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Data Layer                                 │
├─────────────────────┬─────────────────────┬─────────────────────┤
│   PostgreSQL        │   Redis Cache       │   File Storage      │
│   (Primary DB)      │   (Session, Cache)  │   (Models, Data)    │
└─────────────────────┴─────────────────────┴─────────────────────┘
```

## 2. Component Architecture

### 2.1 Data Flow Architecture

```
External Data Sources
        │
        ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Ingestion │───▶│   Data Storage  │───▶│   Data Processing│
│   Service        │    │   Layer         │    │   Pipeline      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                      │
                                                      ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   ML Training   │◀───│   Feature Store │◀───│   Feature       │
│   Pipeline      │    │                 │    │   Engineering   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
        │                                            │
        ▼                                            ▼
┌─────────────────┐                        ┌─────────────────┐
│   Model Registry│                        │   Processed     │
│                 │                        │   Features      │
└─────────────────┘                        └─────────────────┘
        │                                            │
        ▼                                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Inference Engine                           │
│                    (FastAPI Service)                           │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Results & API                             │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Microservices Architecture

#### 2.2.1 Data Service (`data-service`)
- **Purpose**: Data ingestion, validation, and storage
- **Technologies**: FastAPI, SQLAlchemy, Pandas
- **Endpoints**:
  - `/data/ingest` - Ingest new land records
  - `/data/validate` - Validate data quality
  - `/data/sync` - Sync with external sources

#### 2.2.2 Feature Engineering Service (`feature-service`)
- **Purpose**: Generate and manage features for ML models
- **Technologies**: Python, FeatureTools, NumPy
- **Components**:
  - Feature generators
  - Feature validators
  - Feature store interface

#### 2.2.3 ML Training Service (`ml-training-service`)
- **Purpose**: Train and evaluate ML models
- **Technologies**: scikit-learn, XGBoost, MLflow
- **Components**:
  - Training pipeline orchestrator
  - Hyperparameter tuning
  - Model evaluation

#### 2.2.4 Prediction Service (`prediction-service`)
- **Purpose**: Serve predictions via API
- **Technologies**: FastAPI, ONNX, Redis
- **Features**:
  - Real-time predictions
  - Batch predictions
  - Model versioning

#### 2.2.5 Analytics Service (`analytics-service`)
- **Purpose**: Provide analytics and insights
- **Technologies**: Plotly, Pandas, GeoPandas
- **Features**:
  - Risk dashboards
  - Spatial analytics
  - Trend analysis

## 3. Data Architecture

### 3.1 Data Model

#### 3.1.1 Core Entities

```sql
-- Land Records Table
CREATE TABLE land_records (
    id UUID PRIMARY KEY,
    parcel_id VARCHAR(50) UNIQUE NOT NULL,
    location_lat DECIMAL(10, 8),
    location_lng DECIMAL(11, 8),
    area_sqm DECIMAL(12, 2),
    land_use_type VARCHAR(50),
    soil_type VARCHAR(50),
    ownership_type VARCHAR(50),
    owner_id UUID,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
);

-- Owners Table
CREATE TABLE owners (
    id UUID PRIMARY KEY,
    name VARCHAR(255),
    type VARCHAR(50), -- individual, family, community, government
    ownership_duration INTEGER, -- in years
    contact_info JSONB
);

-- Dispute Records Table
CREATE TABLE dispute_records (
    id UUID PRIMARY KEY,
    land_record_id UUID REFERENCES land_records(id),
    dispute_type VARCHAR(100),
    start_date DATE,
    resolution_date DATE,
    status VARCHAR(50), -- ongoing, resolved, pending
    risk_level INTEGER, -- 0: Low, 1: Medium, 2: High, 3: Critical
    description TEXT
);

-- Features Table (Materialized View)
CREATE TABLE land_features (
    land_record_id UUID,
    feature_name VARCHAR(100),
    feature_value DECIMAL(15, 6),
    feature_date TIMESTAMP,
    PRIMARY KEY (land_record_id, feature_name)
);
```

#### 3.1.2 Data Lake Structure

```
data/
├── raw/
│   ├── land_records/
│   ├── weather_data/
│   ├── market_data/
│   └── administrative_data/
├── processed/
│   ├── features/
│   ├── training_sets/
│   └── validation_sets/
└── models/
    ├── trained/
    ├── deployed/
    └── archived/
```

### 3.2 Feature Store Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Feature Store                            │
├─────────────────────┬─────────────────────┬─────────────────┤
│   Online Store      │   Offline Store     │   Metadata      │
│   (Redis)           │   (Parquet/S3)      │   (PostgreSQL)  │
│                     │                     │                 │
│ • Low latency       │ • Batch queries     │ • Feature       │
│ • Real-time         │ • Historical data   │   definitions  │
│ • Cached features   │ • Training sets     │ • Lineage       │
│                     │                     │ • Statistics    │
└─────────────────────┴─────────────────────┴─────────────────┘
```

## 4. Machine Learning Pipeline Architecture

### 4.1 Training Pipeline

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data          │    │   Feature       │    │   Model         │
│   Collection    │───▶│   Engineering   │───▶│   Training      │
│                 │    │                 │    │                 │
│ • Raw data      │    │ • Transform     │    │ • Multiple      │
│ • Validation    │    │ • Scaling       │    │   algorithms    │
│ • Cleaning      │    │ • Selection     │    │ • Hyperparameter │
└─────────────────┘    └─────────────────┘    │   tuning        │
                                      ▼         └─────────────────┘
                            ┌─────────────────┐              │
                            │   Feature Store │◀─────────────┘
                            └─────────────────┘
                                      │
                                      ▼
                            ┌─────────────────┐
                            │   Model         │
                            │   Evaluation    │
                            │                 │
                            │ • Cross-val     │
                            │ • Metrics       │
                            │ • Explainability│
                            └─────────────────┘
                                      │
                                      ▼
                            ┌─────────────────┐
                            │   Model         │
                            │   Registry      │
                            └─────────────────┘
```

### 4.2 Inference Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   API Request   │    │   Feature       │    │   Model         │
│                 │───▶│   Extraction    │───▶│   Inference     │
│ • Land ID       │    │                 │    │                 │
│ • Location      │    │ • Real-time     │    │ • Ensemble      │
│ • Context       │    │ • Pre-computed  │    │ • Probability   │
│                 │    │ • Cache lookup  │    │ • Explainability│
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                      ▲                       │
                                      │                       ▼
                            ┌─────────────────┐    ┌─────────────────┐
                            │   Response      │◀───│   Post-         │
                            │   Generation    │    │   Processing    │
                            │                 │    │                 │
                            │ • Risk score    │    │ • Formatting    │
                            │ • Factors       │    │ • Logging       │
                            │ • Confidence    │    │ • Monitoring    │
                            └─────────────────┘    └─────────────────┘
```

## 5. Security Architecture

### 5.1 Authentication & Authorization

```
┌─────────────────────────────────────────────────────────────┐
│                      API Gateway                            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │   OAuth2    │  │   JWT       │  │   Rate Limiting     │   │
│  │   Provider  │  │   Tokens    │  │   (Redis)           │   │
│  └─────────────┘  └─────────────┘  └─────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────┐
│                    Service Mesh                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │   mTLS      │  │   Service   │  │   Policy            │   │
│  │   between   │  │   to Service│  │   Enforcement       │   │
│  │   Services  │  │   Auth      │  │   (OPA)             │   │
│  └─────────────┘  └─────────────┘  └─────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 5.2 Data Security

- **Encryption at Rest**: AES-256 for database
- **Encryption in Transit**: TLS 1.3 for all communications
- **Data Masking**: Sensitive data in logs and monitoring
- **Access Control**: RBAC with least privilege
- **Audit Logging**: All data access logged

## 6. Scalability Architecture

### 6.1 Horizontal Scaling Strategy

```
┌─────────────────────────────────────────────────────────────┐
│                    Load Balancer                             │
│                 (NGINX/HAProxy)                             │
└─────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────┐
│                  Application Layer                           │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │   Service   │  │   Service   │  │   Service           │   │
│  │   Instance  │  │   Instance  │  │   Instance          │   │
│  │   #1        │  │   #2        │  │   #3                │   │
│  └─────────────┘  └─────────────┘  └─────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────┐
│                    Data Layer                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │   Primary   │  │   Read      │  │   Cache Cluster     │   │
│  │   DB        │  │   Replicas  │  │   (Redis Cluster)   │   │
│  │   (Master)  │  │   (Slaves)  │  │                     │   │
│  └─────────────┘  └─────────────┘  └─────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 6.2 Caching Strategy

- **L1 Cache**: In-memory (per instance)
- **L2 Cache**: Redis cluster (shared)
- **CDN**: Static assets
- **Model Cache**: Pre-loaded models in memory

## 7. Monitoring & Observability

### 7.1 Monitoring Stack

```
┌─────────────────────────────────────────────────────────────┐
│                    Metrics Collection                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │   Prometheus│  │   Grafana   │  │   AlertManager      │   │
│  │   Server    │  │   Dashboard │  │                     │   │
│  └─────────────┘  └─────────────┘  └─────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────┐
│                    Logging                                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │   ELK Stack │  │   Structured│  │   Distributed       │   │
│  │             │  │   Logging   │  │   Tracing           │   │
│  └─────────────┘  └─────────────┘  │   (Jaeger)          │   │
│                                             └─────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 7.2 Key Metrics

- **System Metrics**: CPU, Memory, Disk, Network
- **Application Metrics**: Request rate, latency, error rate
- **ML Metrics**: Model performance, prediction latency, drift
- **Business Metrics**: User engagement, feature usage

## 8. Deployment Architecture

### 8.1 Container Strategy

```dockerfile
# Multi-stage build for production
FROM python:3.9-slim as base
# Install dependencies
FROM base as dependencies
# Application layer
FROM dependencies as application
# Production optimizations
FROM application as production
```

### 8.2 Orchestration

- **Development**: Docker Compose
- **Staging**: Kubernetes (minikube/Kind)
- **Production**: Kubernetes (EKS/GKE/AKS)

### 8.3 CI/CD Pipeline (Optional)

```
Git Push → Build Tests → Unit Tests → Integration Tests →
Security Scan → Model Tests → Staging Deployment →
E2E Tests → Production Deployment
```

## 9. Disaster Recovery & Backup

### 9.1 Backup Strategy

- **Database**: Daily full backups, hourly incremental
- **Models**: Versioned in registry, S3 backup
- **Configuration**: Git versioning
- **Data**: Replication across regions

### 9.2 Recovery Procedures

- **RTO**: 4 hours
- **RPO**: 1 hour
- **Failover**: Automated with manual override
- **Rollback**: Version-controlled deployments

---

## Architecture Decision Records (ADRs)

### ADR-001: Microservices vs Monolith
**Decision**: Adopt microservices architecture
**Rationale**: Scalability, team autonomy, technology flexibility
**Consequences**: Increased complexity, network latency

### ADR-002: Database Selection
**Decision**: PostgreSQL as primary database
**Rationale**: ACID compliance, JSON support, geospatial features
**Consequences**: Vertical scaling limits

### ADR-003: ML Framework
**Decision**: scikit-learn + XGBoost for core models
**Rationale**: Performance, interpretability, ecosystem support
**Consequences**: Limited deep learning capabilities

---

## Document Version Control
| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2025-12-06 | Architecture Team | Initial version |