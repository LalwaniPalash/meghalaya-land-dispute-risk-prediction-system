# Deployment Guide

## Overview

This guide provides instructions for deploying the Meghalaya Land Dispute Risk Prediction System in various environments.

## Prerequisites

- Docker and Docker Compose
- At least 4GB RAM
- 10GB disk space
- Python 3.9+ (for local development)

## Quick Start (Docker Compose)

1. **Clone the repository**:
```bash
git clone https://github.com/LalwaniPalash/meghalaya-land-dispute-risk-prediction-system.git
cd meghalaya-land-dispute-risk-prediction-system
```

2. **Copy environment template**:
```bash
cp .env.example .env
# Edit .env with your configuration
```

3. **Generate synthetic data**:
```bash
docker-compose run --rm api python scripts/generate_synthetic_data.py
```

4. **Train models**:
```bash
docker-compose run --rm api python scripts/train_models.py
```

5. **Start services**:
```bash
docker-compose up -d
```

6. **Verify deployment**:
```bash
curl http://localhost/health
```

## Environment Configuration

### Required Environment Variables

```bash
# Database
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=meghalaya_land_db
POSTGRES_USER=postgres
POSTGRES_PASSWORD=secure_password

# Redis
REDIS_HOST=redis
REDIS_PORT=6379

# Security
JWT_SECRET=your-super-secret-jwt-key
API_SECRET_KEY=your-api-secret-key
```

### Optional Variables

```bash
# API Settings
DEBUG=false
LOG_LEVEL=INFO
MAX_WORKERS=4

# CORS
CORS_ORIGINS=["https://yourdomain.com"]
```

## Production Deployment

### AWS ECS

1. **Build and push to ECR**:
```bash
# Build
docker build -t meghalaya-land-api -f docker/Dockerfile .

# Tag
docker tag meghalaya-land-api:latest <aws-account-id>.dkr.ecr.<region>.amazonaws.com/meghalaya-land-api:latest

# Push
docker push <aws-account-id>.dkr.ecr.<region>.amazonaws.com/meghalaya-land-api:latest
```

2. **Deploy to ECS**:
- Create ECS cluster
- Define task definition
- Create service
- Configure load balancer

### Google Cloud Run

1. **Build and deploy**:
```bash
# Build
gcloud builds submit --tag gcr.io/<project-id>/meghalaya-land-api

# Deploy
gcloud run deploy meghalaya-land-api \
  --image gcr.io/<project-id>/meghalaya-land-api \
  --platform managed \
  --region <region> \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --max-instances 10
```

### Azure Container Instances

1. **Create resource group**:
```bash
az group create --name meghalaya-land-rg --location <location>
```

2. **Deploy container**:
```bash
az container create \
  --resource-group meghalaya-land-rg \
  --name meghalaya-land-api \
  --image <registry>/meghalaya-land-api:latest \
  --cpu 2 \
  --memory 4 \
  --ports 8000 \
  --environment-variables \
    POSTGRES_HOST=<postgres-host> \
    POSTGRES_PASSWORD=<secure-password>
```

## Database Setup

### PostgreSQL

1. **Create database**:
```sql
CREATE DATABASE meghalaya_land_db;
CREATE USER meghalaya_user WITH ENCRYPTED PASSWORD 'secure_password';
GRANT ALL PRIVILEGES ON DATABASE meghalaya_land_db TO meghalaya_user;
```

2. **Run migrations**:
```bash
docker-compose exec postgres psql -U postgres -d meghalaya_land_db -f /docker-entrypoint-initdb.d/init.sql
```

## SSL/TLS Configuration

### Nginx with Let's Encrypt

1. **Install certbot**:
```bash
apt-get update
apt-get install certbot python3-certbot-nginx
```

2. **Obtain certificate**:
```bash
certbot --nginx -d yourdomain.com
```

3. **Update nginx config** to include SSL configuration

### Self-signed certificates (for development)

```bash
mkdir -p docker/ssl
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout docker/ssl/nginx.key \
  -out docker/ssl/nginx.crt
```

## Monitoring

### Prometheus Metrics

Access Prometheus at: `http://localhost:9090`

Default metrics collected:
- Request count and latency
- Model prediction count
- Error rates
- System resource usage

### Grafana Dashboard

Access Grafana at: `http://localhost:3000`
- Username: admin
- Password: admin (change in production)

### Log Management

Logs are configured to rotate daily with 30-day retention. Configure centralized logging in production using:
- ELK Stack
- AWS CloudWatch
- Google Cloud Logging

## Performance Tuning

### API Optimization

1. **Enable caching**:
```python
# In config.yaml
performance:
  cache:
    enabled: true
    ttl: 3600
```

2. **Adjust worker count**:
```yaml
# In docker-compose.yml
api:
  environment:
    - MAX_WORKERS=8
```

3. **Optimize database**:
```sql
-- Add indexes
CREATE INDEX CONCURRENTLY idx_land_records_location
ON land_records (latitude, longitude);
```

### Model Optimization

1. **Enable ONNX for faster inference** (future enhancement)
2. **Use model quantization** for deployment
3. **Implement A/B testing** for model versions

## Security Checklist

- [ ] Change all default passwords
- [ ] Use environment variables for secrets
- [ ] Enable HTTPS/TLS
- [ ] Configure CORS properly
- [ ] Implement rate limiting
- [ ] Set up monitoring and alerts
- [ ] Regular security updates
- [ ] Access control and authentication

## Backup Strategy

### Database Backup

```bash
# Daily backup
docker-compose exec postgres pg_dump -U postgres meghalaya_land_db > backup_$(date +%Y%m%d).sql

# Restore
docker-compose exec -T postgres psql -U postgres meghalaya_land_db < backup_20251206.sql
```

### Model Backup

```bash
# Backup models
tar -czf models_backup_$(date +%Y%m%d).tar.gz models/

# Backup configuration
cp config.yaml config_backup_$(date +%Y%m%d).yaml
```

## Troubleshooting

### Common Issues

1. **Model not loading**:
   - Check model file exists in `/app/models/`
   - Verify file permissions
   - Check logs for errors

2. **Database connection failed**:
   - Verify database is running
   - Check connection parameters
   - Test connectivity

3. **High memory usage**:
   - Reduce batch size
   - Enable model quantization
   - Increase container memory limits

4. **Slow predictions**:
   - Enable caching
   - Optimize feature engineering
   - Consider model optimization

### Health Checks

```bash
# API health
curl -f http://localhost/health

# Database health
docker-compose exec postgres pg_isready -U postgres

# Redis health
docker-compose exec redis redis-cli ping
```

## Scaling Considerations

### Horizontal Scaling

- Use load balancer (nginx, HAProxy)
- Deploy multiple API instances
- Implement session affinity if needed

### Vertical Scaling

- Increase CPU and memory allocation
- Optimize model inference
- Use GPU acceleration for models

### Auto-scaling

- Kubernetes HPA (Horizontal Pod Autoscaler)
- AWS Auto Scaling Groups
- Google Cloud Autoscaler

## Maintenance

### Regular Tasks

1. **Weekly**:
   - Check error logs
   - Monitor performance metrics
   - Review resource usage

2. **Monthly**:
   - Update dependencies
   - Security patches
   - Model retraining (if needed)

3. **Quarterly**:
   - Performance tuning
   - Capacity planning
   - Disaster recovery testing

### Rollback Procedure

1. **Quick rollback** (Docker):
```bash
docker-compose pull <previous-tag>
docker-compose up -d
```

2. **Database rollback**:
```bash
# Point-in-time recovery
pg_ctl start -D /var/lib/postgresql/data -W
```

## Support

For deployment issues:
- Email: lalwani.p@nlumeg.ac.in
- GitHub Issues: https://github.com/LalwaniPalash/meghalaya-land-dispute-risk-prediction-system/issues