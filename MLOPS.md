# MLOps Architecture & Implementation Guide

## Overview

This document describes the MLOps (Machine Learning Operations) architecture for the Government Document Verification System. The system implements a complete Dev/Staging/Production workflow with model training, versioning, deployment, and monitoring capabilities.

## MLOps Principles

1. **Reproducibility**: All experiments and models are versioned and reproducible
2. **Automation**: Training, testing, and deployment are automated
3. **Monitoring**: Continuous monitoring of models in production
4. **Governance**: Model registry and approval workflows
5. **Scalability**: Support for training on growing datasets

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Development Environment                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │   Training   │  │  Experiment  │  │   Testing    │      │
│  │   Pipeline   │  │   Tracking   │  │   & Debug   │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    Staging Environment                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │   Model      │  │  Integration  │  │ Performance │      │
│  │  Validation  │  │    Testing    │  │   Testing    │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   Production Environment                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │   Model      │  │  Monitoring  │  │   Serving    │      │
│  │   Serving    │  │  & Alerting  │  │  & Scaling   │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. Model Versioning & Registry

#### MLflow Integration

**Purpose**: Track experiments, version models, and manage model registry

**Setup**:
```python
# mlflow_config.py
import mlflow
from mlflow.tracking import MlflowClient

MLFLOW_TRACKING_URI = "file:///path/to/mlruns"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()
```

**Model Registry Workflow**:
1. **Experiment Tracking**: Log training runs, metrics, parameters
2. **Model Logging**: Save models with metadata
3. **Model Staging**: Promote models to staging
4. **Model Production**: Promote models to production
5. **Model Rollback**: Revert to previous version if needed

**Example Training with MLflow**:
```python
import mlflow
import mlflow.pytorch

with mlflow.start_run():
    # Log parameters
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("batch_size", 32)
    
    # Train model
    model = train_model(...)
    
    # Log metrics
    mlflow.log_metric("accuracy", 0.95)
    mlflow.log_metric("f1_score", 0.93)
    
    # Log model
    mlflow.pytorch.log_model(model, "model")
    
    # Register model
    model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    mlflow.register_model(model_uri, "DocumentClassifier")
```

## Current Repository Implementation (What’s actually built)

### Implemented MLOps code

- **Experiment tracking wrapper**: `src/mlops/experiment_tracker.py`
- **Model registry helper**: `src/mlops/model_registry.py`
- **Model loader (pyfunc)**: `src/mlops/model_serving.py`
- **Prometheus metric primitives**: `src/mlops/monitoring.py`

### Implemented training → registry workflow

- Training logs the trained PyTorch model as an MLflow artifact and registers it in the Model Registry:
  - `src/training/model_training/classifier_trainer.py`
- CLI supports model name + optional stage promotion:
  - `scripts/train.py` (`--model-name`, `--promote-stage`)
- Manual promotion helper:
  - `scripts/promote_model.py`

### Implemented inference from registry (optional)

`DocumentClassifier` can optionally load a trained MLflow model from the Model Registry and use it for classification.

- Loader: `src/classification/models/mlflow_image_classifier.py`
- Enable via config:
  - `config/config.yaml`
    - `model.use_mlflow_classifier: true`
    - `model.registry_model_name: DocumentClassifier`
    - `model.registry_stage: Production`
    - `mlflow.tracking_uri: file://./mlruns`

If the MLflow model is not available, the system falls back to handler-based classification.

#### DVC (Data Version Control)

**Purpose**: Version control for datasets

**Setup**:
```bash
# Initialize DVC
dvc init

# Add data directory
dvc add data/training/aadhaar/

# Commit to Git
git add data/training/aadhaar.dvc .dvcignore
git commit -m "Add Aadhaar training dataset"
```

**Data Pipeline**:
```yaml
# dvc.yaml
stages:
  prepare_data:
    cmd: python scripts/data_prep.py
    deps:
      - data/raw/aadhaar/
    outs:
      - data/training/aadhaar/
    metrics:
      - metrics/data_stats.json
```

### 2. Training Pipeline

#### Training Orchestration

**Components**:
- Data preparation
- Model training
- Model evaluation
- Model registration

**Training Script Structure**:
```python
# scripts/train.py
import mlflow
from src.training.training_pipeline import TrainingPipeline
from src.training.model_training.classifier_trainer import ClassifierTrainer

def main():
    # Initialize training pipeline
    pipeline = TrainingPipeline(
        document_type="aadhaar",
        config_path="config/config.dev.yaml"
    )
    
    # Prepare data
    dataset = pipeline.prepare_data()
    
    # Train model
    trainer = ClassifierTrainer(
        model_type="layoutlm",
        dataset=dataset
    )
    
    # Start MLflow run
    with mlflow.start_run():
        model = trainer.train()
        
        # Evaluate
        metrics = trainer.evaluate()
        
        # Log to MLflow
        mlflow.log_metrics(metrics)
        mlflow.pytorch.log_model(model, "model")
        
        # Register model
        pipeline.register_model(model, metrics)
```

#### Automated Training

**Triggered by**:
- New data available (scheduled check)
- Manual trigger via API
- CI/CD pipeline (on data updates)

**Training Workflow**:
```yaml
# .github/workflows/train.yml
name: Train Model

on:
  schedule:
    - cron: '0 2 * * 0'  # Weekly on Sunday
  workflow_dispatch:  # Manual trigger

jobs:
  train:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Setup Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Train model
        run: python scripts/train.py --document-type aadhaar
      - name: Evaluate model
        run: python scripts/evaluate.py --model-version latest
      - name: Deploy to staging
        if: success()
        run: echo "Deployment script is project-specific (not implemented yet). Use Docker/K8s manifests or uvicorn for now."
```

### 3. CI/CD Pipeline

#### Continuous Integration

**Stages**:
1. **Code Quality**: Linting, type checking
2. **Unit Tests**: Run test suite
3. **Integration Tests**: Test pipeline components
4. **Build**: Create Docker images

**CI Configuration**:
```yaml
# .github/workflows/ci.yml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Setup Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Lint
        run: flake8 src/
      - name: Type check
        run: mypy src/
      - name: Test
        run: pytest tests/ --cov=src
      - name: Build Docker image
        run: docker build -t doc-verification:latest .
```

#### Continuous Deployment

**Environments**:
- **Dev**: Auto-deploy on merge to develop branch
- **Staging**: Auto-deploy on merge to staging branch
- **Production**: Manual approval required

**Deployment Pipeline**:
```yaml
# .github/workflows/deploy.yml
name: Deploy

on:
  push:
    branches: [main, staging, develop]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Build and push Docker image
        run: |
          docker build -t doc-verification:${{ github.ref_name }} .
          docker push doc-verification:${{ github.ref_name }}
      - name: Deploy to environment
        if: github.ref_name == 'develop'
        run: |
          kubectl set image deployment/doc-verification \
            doc-verification=doc-verification:develop \
            -n dev
      - name: Deploy to staging
        if: github.ref_name == 'staging'
        run: |
          kubectl set image deployment/doc-verification \
            doc-verification=doc-verification:staging \
            -n staging
      - name: Deploy to production
        if: github.ref_name == 'main'
        run: |
          # Requires manual approval
          kubectl set image deployment/doc-verification \
            doc-verification=doc-verification:main \
            -n prod
```

### 4. Environment Configuration

#### Development Environment

**Purpose**: Local development and experimentation

**Configuration**:
```yaml
# config/config.dev.yaml
environment: development

mlflow:
  tracking_uri: file://./mlruns
  experiment_name: dev-experiments

training:
  batch_size: 16
  epochs: 10
  learning_rate: 0.001
  enable_gpu: false

model:
  cache_dir: ./models/cache
  checkpoint_dir: ./models/checkpoints

logging:
  level: DEBUG
  file: ./logs/dev.log
```

**Setup**:
```bash
# Start development services
docker-compose -f docker/docker-compose.dev.yml up -d

# Run training locally
python scripts/train.py --env dev --document-type aadhaar
```

#### Staging Environment

**Purpose**: Pre-production testing and validation

**Configuration**:
```yaml
# config/config.staging.yaml
environment: staging

mlflow:
  tracking_uri: http://mlflow-staging:5000
  experiment_name: staging-experiments

training:
  batch_size: 32
  epochs: 20
  learning_rate: 0.0005
  enable_gpu: true

model:
  registry: staging-registry
  auto_deploy: false  # Manual approval required

monitoring:
  enabled: true
  prometheus_url: http://prometheus-staging:9090
```

**Deployment**:
```bash
# Deploy to staging
kubectl apply -f k8s/staging/

# Run validation tests
pytest tests/integration/ -m staging
```

#### Production Environment

**Purpose**: Live production system

**Configuration**:
```yaml
# config/config.prod.yaml
environment: production

mlflow:
  tracking_uri: http://mlflow-prod:5000
  experiment_name: production-models

model:
  registry: production-registry
  version: latest
  auto_rollback: true
  rollback_threshold: 0.05  # 5% performance drop

monitoring:
  enabled: true
  prometheus_url: http://prometheus-prod:9090
  alerting:
    enabled: true
    slack_webhook: ${SLACK_WEBHOOK}

scaling:
  min_replicas: 3
  max_replicas: 10
  target_cpu: 70
```

**Deployment**:
```bash
# Deploy to production (requires approval)
kubectl apply -f k8s/prod/

# Monitor deployment
kubectl rollout status deployment/doc-verification -n prod
```

### 5. Model Monitoring

#### Metrics Collection

**Prometheus Metrics**:
- Model inference latency
- Model accuracy (if ground truth available)
- Request rate
- Error rate
- Resource usage (CPU, memory, GPU)

**Custom Metrics**:
```python
# src/mlops/monitoring.py
from prometheus_client import Counter, Histogram, Gauge

inference_latency = Histogram(
    'model_inference_latency_seconds',
    'Time spent processing inference'
)

model_accuracy = Gauge(
    'model_accuracy',
    'Current model accuracy'
)

request_count = Counter(
    'model_requests_total',
    'Total number of requests'
)
```

#### Data Drift Detection

**Methods**:
- Statistical tests (KS test, Chi-square)
- Distribution comparison
- Feature importance changes

**Implementation**:
```python
# src/mlops/monitoring.py
from scipy import stats

def detect_drift(reference_data, current_data):
    """Detect data drift using statistical tests"""
    drift_detected = False
    
    for feature in reference_data.columns:
        ref_dist = reference_data[feature]
        curr_dist = current_data[feature]
        
        # Kolmogorov-Smirnov test
        statistic, p_value = stats.ks_2samp(ref_dist, curr_dist)
        
        if p_value < 0.05:  # Significant difference
            drift_detected = True
            logger.warning(f"Drift detected in {feature}")
    
    return drift_detected
```

#### Alerting

**Alert Conditions**:
- Model accuracy drops below threshold
- Inference latency exceeds threshold
- Error rate exceeds threshold
- Data drift detected
- Resource usage exceeds limits

**Alert Configuration**:
```yaml
# monitoring/alerts.yml
groups:
  - name: model_alerts
    rules:
      - alert: ModelAccuracyLow
        expr: model_accuracy < 0.85
        for: 5m
        annotations:
          summary: "Model accuracy is below threshold"
      
      - alert: HighLatency
        expr: model_inference_latency_seconds > 2
        for: 5m
        annotations:
          summary: "Model inference latency is high"
```

### 6. Model Serving

#### Model Deployment

**Options**:
1. **MLflow Model Serving**: Simple deployment
2. **FastAPI Service**: Custom API with model loading
3. **Kubernetes Deployment**: Scalable production deployment

**FastAPI Model Serving**:
```python
# src/api/model_serving.py
from fastapi import FastAPI
import mlflow.pyfunc

app = FastAPI()

# Load model from registry
model = mlflow.pyfunc.load_model(
    model_uri=f"models:/DocumentClassifier/Production"
)

@app.post("/predict")
async def predict(document: bytes):
    result = model.predict(document)
    return result
```

#### A/B Testing

**Implementation**:
```python
# src/mlops/ab_testing.py
class ABTesting:
    def __init__(self):
        self.models = {
            'A': load_model('production'),
            'B': load_model('candidate')
        }
        self.traffic_split = 0.1  # 10% to model B
    
    def route_request(self, document):
        import random
        if random.random() < self.traffic_split:
            model = self.models['B']
            variant = 'B'
        else:
            model = self.models['A']
            variant = 'A'
        
        result = model.predict(document)
        self.log_result(variant, result)
        return result
```

### 7. Orchestration

#### Kubernetes Deployment

**Deployment Manifest**:
```yaml
# k8s/prod/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: doc-verification
  namespace: prod
spec:
  replicas: 3
  selector:
    matchLabels:
      app: doc-verification
  template:
    metadata:
      labels:
        app: doc-verification
    spec:
      containers:
      - name: api
        image: doc-verification:latest
        ports:
        - containerPort: 8000
        env:
        - name: ENVIRONMENT
          value: "production"
        - name: MLFLOW_TRACKING_URI
          valueFrom:
            configMapKeyRef:
              name: mlflow-config
              key: tracking_uri
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
```

#### Docker Compose (Alternative)

**For smaller deployments**:
```yaml
# docker/docker-compose.yml
version: '3.8'

services:
  api:
    build:
      context: .
      dockerfile: docker/Dockerfile.prod
    ports:
      - "8000:8000"
    environment:
      - ENVIRONMENT=production
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    depends_on:
      - redis
      - mlflow
  
  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
  
  mlflow:
    image: ghcr.io/mlflow/mlflow:latest
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/mlflow/mlruns
    environment:
      - BACKEND_STORE_URI=sqlite:///mlflow.db
```

### 8. Training Data Management

#### Data Collection

**Sources**:
- Processed documents from production (with consent)
- Manually collected samples
- Synthetic data generation

**Data Pipeline**:
```python
# src/training/data_preparation/data_collector.py
class DataCollector:
    def collect_from_production(self, document_type, limit=100):
        """Collect processed documents for training"""
        # Query production database
        documents = query_processed_documents(
            document_type=document_type,
            limit=limit,
            include_labels=True
        )
        return documents
    
    def save_to_training_set(self, documents, document_type):
        """Save to training dataset"""
        path = f"data/training/{document_type}/"
        for doc in documents:
            save_document(doc, path)
```

#### Annotation Tool

**Features**:
- Document labeling interface
- Field annotation
- Quality annotation
- Export to training format

**Usage**:
```bash
python scripts/annotate.py --document-type aadhaar --input data/raw/aadhaar/
```

### 9. Best Practices

1. **Version Everything**: Code, data, models, configs
2. **Automate Testing**: Unit, integration, e2e tests
3. **Monitor Continuously**: Metrics, logs, alerts
4. **Document Changes**: Changelog, model cards
5. **Gradual Rollout**: Staging → Canary → Production
6. **Rollback Plan**: Always have a rollback strategy
7. **Security**: Secure model registry, encrypted data
8. **Cost Management**: Monitor resource usage

### 10. Workflow Examples

#### Adding New Training Data

```bash
# 1. Collect new data
python scripts/collect_training_data.py --document-type aadhaar

# 2. Annotate
python scripts/annotate.py --document-type aadhaar

# 3. Version data with DVC
dvc add data/training/aadhaar/
git add data/training/aadhaar.dvc
git commit -m "Add new Aadhaar training data"

# 4. Train model
python scripts/train.py --document-type aadhaar

# 5. Evaluate
python scripts/evaluate.py --model-version latest

# 6. Deploy to staging
# (Project-specific; not implemented yet) Use Docker compose / Kubernetes manifests when you add them.
```

#### Model Update Workflow

```bash
# 1. Train new model version
python scripts/train.py --document-type aadhaar

# 2. Compare with production
python scripts/compare_models.py --model-a production --model-b latest

# 3. Promote to staging
mlflow.register_model(
    model_uri="runs:/<run_id>/model",
    name="DocumentClassifier",
    tags={"stage": "staging"}
)

# 4. Validate in staging
pytest tests/integration/ -m staging

# 5. Promote to production (manual approval)
mlflow.register_model(
    model_uri="models:/DocumentClassifier/Staging",
    name="DocumentClassifier",
    tags={"stage": "production"}
)
```

## Summary

This MLOps architecture provides:
- ✅ Complete Dev/Staging/Production workflow
- ✅ Model versioning and registry
- ✅ Automated training and deployment
- ✅ Continuous monitoring and alerting
- ✅ Data versioning and management
- ✅ Scalable orchestration
- ✅ Reproducible experiments

All components use open-source tools and can be self-hosted.
