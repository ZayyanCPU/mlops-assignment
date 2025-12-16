# MLOps Loan Prediction Pipeline

A complete end-to-end MLOps project demonstrating machine learning best practices including model training, API serving, data versioning, workflow orchestration, containerization, and testing.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-orange)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![Airflow](https://img.shields.io/badge/Apache%20Airflow-2.7-red)
![DVC](https://img.shields.io/badge/DVC-3.0+-purple)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Quick Start](#quick-start)
- [Usage](#-usage)
  - [Training the Model](#training-the-model)
  - [Running the API](#running-the-api)
  - [API Endpoints](#api-endpoints)
- [Docker Deployment](#-docker-deployment)
- [Apache Airflow Pipeline](#-apache-airflow-pipeline)
- [Data Version Control (DVC)](#-data-version-control-dvc)
- [Testing](#-testing)
- [API Documentation](#-api-documentation)
- [Model Information](#-model-information)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

This project implements a **Loan Prediction System** using machine learning. The system predicts whether a loan application will be approved or rejected based on applicant features such as age, income, credit score, and years of employment.

The project follows MLOps best practices including:
- **Reproducible ML pipelines** with DVC
- **Automated workflow orchestration** with Apache Airflow
- **RESTful API serving** with FastAPI
- **Containerization** with Docker
- **Comprehensive testing** with pytest

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **ML Model Training** | Random Forest classifier with hyperparameter tuning |
| 🌐 **REST API** | FastAPI-based prediction service with Swagger docs |
| 📦 **Containerization** | Docker support for consistent deployments |
| 🔄 **Pipeline Orchestration** | Apache Airflow DAGs for automated workflows |
| 📊 **Data Versioning** | DVC for tracking data and model versions |
| ✅ **Testing** | Comprehensive unit tests with pytest |
| 📝 **API Documentation** | Auto-generated OpenAPI/Swagger documentation |

---

## 📁 Project Structure

```
ML Assignment 2/
│
├── api/                        # FastAPI Application
│   ├── __init__.py
│   └── main.py                 # API endpoints and prediction logic
│
├── src/                        # Source Code
│   ├── __init__.py
│   ├── generate_data.py        # Synthetic data generation
│   └── train.py                # Model training pipeline
│
├── dags/                       # Apache Airflow DAGs
│   └── train_pipeline.py       # ML training workflow DAG
│
├── data/                       # Dataset Directory
│   ├── dataset.csv             # Training dataset
│   └── dataset.csv.dvc         # DVC tracking file
│
├── models/                     # Trained Models
│   └── model.pkl               # Serialized model & scaler
│
├── tests/                      # Unit Tests
│   ├── __init__.py
│   └── test_train.py           # Training pipeline tests
│
├── docker-compose.yml          # Airflow orchestration setup
├── Dockerfile                  # API container definition
├── Dockerfile.train            # Training container definition
├── dvc.yaml                    # DVC pipeline configuration
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 🛠 Tech Stack

| Category | Technology |
|----------|------------|
| **Language** | Python 3.10 |
| **ML Framework** | scikit-learn |
| **API Framework** | FastAPI + Uvicorn |
| **Workflow Orchestration** | Apache Airflow 2.7 |
| **Data Versioning** | DVC 3.0 |
| **Containerization** | Docker & Docker Compose |
| **Testing** | pytest, pytest-cov |
| **Data Processing** | pandas, NumPy |
| **Model Serialization** | joblib |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Docker & Docker Compose** (for containerized deployment)
- **Git** (for version control)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "ML Assignment 2"
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\activate
   
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize DVC** (if not already initialized)
   ```bash
   dvc init
   ```

### Quick Start

```bash
# Generate dataset
python src/generate_data.py

# Train the model
python src/train.py

# Start the API server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Visit `http://localhost:8000/docs` for the interactive API documentation.

---

## 📖 Usage

### Training the Model

The training script loads the dataset, preprocesses features, trains a Random Forest classifier, and saves the model.

```bash
python src/train.py
```

**Output:**
```
==================================================
ML TRAINING PIPELINE
==================================================

[Step 1] Loading data...
Loaded dataset with shape: (1000, 5)

[Step 2] Preparing data...
Model training completed!

==================================================
MODEL EVALUATION RESULTS
==================================================
Accuracy: 0.8850

Model saved to: models/model.pkl
```

### Running the API

**Development mode (with auto-reload):**
```bash
uvicorn api.main:app --reload --port 8000
```

**Production mode:**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Root endpoint with API info |
| `GET` | `/health` | Health check endpoint |
| `GET` | `/docs` | Swagger UI documentation |
| `GET` | `/redoc` | ReDoc documentation |
| `POST` | `/predict` | Single prediction |
| `POST` | `/predict/batch` | Batch predictions |
| `GET` | `/model/info` | Model metadata |

#### Example: Single Prediction

**Request:**
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
           "age": 35,
           "income": 75000,
           "credit_score": 720,
           "years_employed": 8
         }'
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.8725,
  "loan_status": "APPROVED",
  "message": "Loan application is APPROVED with 87.25% confidence"
}
```

#### Example: Batch Prediction

**Request:**
```bash
curl -X POST "http://localhost:8000/predict/batch" \
     -H "Content-Type: application/json" \
     -d '{
           "instances": [
             {"age": 35, "income": 75000, "credit_score": 720, "years_employed": 8},
             {"age": 22, "income": 30000, "credit_score": 580, "years_employed": 1}
           ]
         }'
```

**Response:**
```json
{
  "predictions": [
    {"prediction": 1, "probability": 0.8725, "loan_status": "APPROVED"},
    {"prediction": 0, "probability": 0.2341, "loan_status": "REJECTED"}
  ],
  "count": 2
}
```

---

## 🐳 Docker Deployment

### Build and Run API Container

```bash
# Build the Docker image
docker build -t mlops-loan-api .

# Run the container
docker run -p 8000:8000 mlops-loan-api
```

### Using Docker Compose (with Airflow)

```bash
# Set Airflow UID (Linux/macOS)
echo -e "AIRFLOW_UID=$(id -u)" > .env

# For Windows, create .env file with:
# AIRFLOW_UID=50000

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop all services
docker-compose down
```

**Access Points:**
- **Airflow UI:** http://localhost:8080 (default: airflow/airflow)
- **API:** http://localhost:8000

---

## 🔄 Apache Airflow Pipeline

The Airflow DAG (`dags/train_pipeline.py`) orchestrates the complete ML workflow:

```
generate_data → preprocess_data → train_model → evaluate_model → save_model
```

### DAG Tasks

| Task | Description |
|------|-------------|
| `generate_data` | Generate/load synthetic dataset |
| `preprocess_data` | Clean and prepare features |
| `train_model` | Train Random Forest classifier |
| `evaluate_model` | Calculate accuracy and metrics |
| `save_model` | Save model to disk |

### Running the DAG

1. Start Airflow services:
   ```bash
   docker-compose up -d
   ```

2. Access Airflow UI at `http://localhost:8080`

3. Enable and trigger the `ml_training_pipeline` DAG

---

## 📊 Data Version Control (DVC)

DVC tracks the dataset and model files for reproducibility.

### DVC Pipeline

```yaml
stages:
  train_model:
    cmd: python src/train.py
    deps:
      - data/dataset.csv
      - src/train.py
    outs:
      - models/model.pkl
```

### Common DVC Commands

```bash
# Initialize DVC
dvc init

# Track data files
dvc add data/dataset.csv

# Run the pipeline
dvc repro

# Push data to remote storage
dvc push

# Pull data from remote storage
dvc pull

# View pipeline status
dvc status
```

---

## 🧪 Testing

### Run All Tests

```bash
pytest tests/ -v
```

### Run with Coverage

```bash
pytest tests/ -v --cov=src --cov-report=html
```

### Test Categories

| Test Class | Description |
|------------|-------------|
| `TestDataLoading` | Dataset generation and loading tests |
| `TestDataPreparation` | Feature preparation and scaling tests |
| `TestModelTraining` | Model training and evaluation tests |

### Example Test Output

```
========================= test session starts ==========================
tests/test_train.py::TestDataLoading::test_generate_dataset_shape PASSED
tests/test_train.py::TestDataLoading::test_generate_dataset_columns PASSED
tests/test_train.py::TestDataLoading::test_generate_dataset_target_values PASSED
tests/test_train.py::TestDataPreparation::test_prepare_data_split_sizes PASSED
tests/test_train.py::TestDataPreparation::test_prepare_data_feature_count PASSED
========================= 5 passed in 1.23s ============================
```

---

## 📚 API Documentation

FastAPI automatically generates interactive API documentation:

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc
- **OpenAPI JSON:** http://localhost:8000/openapi.json

### Input Schema

```json
{
  "age": 35,              // 18-100, required
  "income": 75000.0,      // >= 0, required
  "credit_score": 720,    // 300-850, required
  "years_employed": 8     // >= 0, required
}
```

### Output Schema

```json
{
  "prediction": 1,
  "probability": 0.8725,
  "loan_status": "APPROVED",
  "message": "Loan application is APPROVED with 87.25% confidence"
}
```

---

## 🧠 Model Information

### Model Details

| Attribute | Value |
|-----------|-------|
| **Algorithm** | Random Forest Classifier |
| **n_estimators** | 100 |
| **max_depth** | 10 |
| **Train/Test Split** | 80/20 |
| **Scaler** | StandardScaler |

### Features

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| `age` | int | 18-100 | Applicant's age |
| `income` | float | ≥ 0 | Annual income |
| `credit_score` | int | 300-850 | Credit score |
| `years_employed` | int | ≥ 0 | Years of employment |

### Target Variable

| Value | Label |
|-------|-------|
| 0 | REJECTED |
| 1 | APPROVED |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style

- Follow PEP 8 guidelines
- Use type hints where applicable
- Write docstrings for functions and classes
- Run linting before commits:
  ```bash
  flake8 src/ api/ tests/
  pylint src/ api/
  ```

---

## 📄 License

This project is for educational purposes as part of an ML Assignment.

---

## 📞 Contact

For questions or issues, please open an issue in the repository.

---

<div align="center">
  <b>Built with ❤️ using Python, FastAPI, scikit-learn, and Docker</b>
</div>
