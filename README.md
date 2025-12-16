# MLOps Assignment - Complete Pipeline

## 📋 Project Overview

This project demonstrates a complete MLOps pipeline including:
- **Data Version Control (DVC)** for dataset management
- **CI/CD with GitHub Actions** for automated testing
- **Docker containerization** for reproducible environments
- **Apache Airflow** for workflow orchestration
- **FastAPI** for ML model serving
- **AWS deployment** (EC2 + S3)

---

## 📁 Project Structure

```
ML Assignment 2/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI/CD pipeline
├── api/
│   ├── __init__.py
│   └── main.py                 # FastAPI application
├── dags/
│   └── train_pipeline.py       # Airflow DAG
├── data/
│   ├── .gitkeep
│   └── dataset.csv.dvc         # DVC tracked dataset
├── models/
│   ├── .gitkeep
│   └── model.pkl               # Trained model (DVC tracked)
├── src/
│   ├── __init__.py
│   ├── generate_data.py        # Dataset generation script
│   └── train.py                # Model training script
├── tests/
│   ├── __init__.py
│   └── test_train.py           # Unit tests
├── .dvc/                       # DVC configuration
├── .dockerignore
├── .dvcignore
├── .gitignore
├── docker-compose.yml          # Airflow setup
├── Dockerfile                  # Main Dockerfile
├── Dockerfile.train            # Training-only Dockerfile
├── dvc.lock                    # DVC pipeline lock file
├── dvc.yaml                    # DVC pipeline definition
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 🚀 Task 1: Project Setup + Version Control (Git + DVC)

### 1.1 Create Project Structure

#### Commands Used:
```powershell
# Initialize Git repository
git init

# Create Python virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### Terminal Output:
```
Initialized empty Git repository in C:/Users/zayya/Downloads/ML Assignment 2/.git/
```

### 1.2 Initialize DVC

#### Commands Used:
```powershell
# Initialize DVC
python -m dvc init

# Add local remote storage
python -m dvc remote add -d myremote ./dvcstore

# Generate dataset
python src/generate_data.py

# Track dataset with DVC
python -m dvc add data/dataset.csv

# Add DVC files to Git
git add data/dataset.csv.dvc .dvc .dvcignore

# Commit changes
git commit -m "Add dataset with DVC"
```

#### Terminal Output:
```
Initialized DVC repository.
Setting 'myremote' as a default remote.
Dataset generated successfully!
Shape: (1000, 5)
Columns: ['age', 'income', 'credit_score', 'years_employed', 'loan_approved']

Class distribution:
loan_approved
1    751
0    249
```

#### DVC File Content (data/dataset.csv.dvc):
```yaml
outs:
- md5: be1c5c54acb869e94827602cc373d591
  size: 19204
  hash: md5
  path: dataset.csv
```

### 1.3 Create Training Pipeline

#### Commands Used:
```powershell
# Add DVC stage for training
python -m dvc stage add -n train_model \
    -d src/train.py \
    -d data/dataset.csv \
    -o models/model.pkl \
    "python src/train.py"

# Run the DVC pipeline
python -m dvc repro

# Check DVC status
python -m dvc status
```

#### Training Output:
```
==================================================
ML TRAINING PIPELINE
==================================================

[Step 1] Loading data...
Loaded dataset with shape: (1000, 5)

[Step 2] Preparing data...
Training samples: 800
Testing samples: 200

[Step 3] Training model...
Model training completed!

[Step 4] Evaluating model...

==================================================
MODEL EVALUATION RESULTS
==================================================
Accuracy: 0.8350

Classification Report:
              precision    recall  f1-score   support

           0       0.68      0.58      0.63        48
           1       0.87      0.91      0.89       152

    accuracy                           0.83       200

[Step 5] Saving model...
Model saved to: models/model.pkl

==================================================
TRAINING PIPELINE COMPLETED SUCCESSFULLY!
==================================================
```

#### DVC Pipeline (dvc.yaml):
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

---

## 🔄 Task 2: CI/CD Pipeline (GitHub Actions)

### 2.1 Workflow File

Located at: `.github/workflows/ci.yml`

The workflow includes:
- **Linting Job**: Runs flake8 and pylint
- **Testing Job**: Runs pytest with coverage
- **Training Verification Job**: Verifies training script works
- **Docker Build Job**: Builds and tests Docker image

#### Workflow Triggers:
- Push to `main` or `master` branch
- Pull requests to `main` or `master` branch

### 2.2 Test Results

#### Commands Used:
```powershell
# Run unit tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --cov=src --cov-report=term-missing
```

#### Test Output:
```
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.0.2
collected 13 items

tests/test_train.py::TestDataLoading::test_generate_dataset_shape PASSED
tests/test_train.py::TestDataLoading::test_generate_dataset_columns PASSED
tests/test_train.py::TestDataLoading::test_generate_dataset_target_values PASSED
tests/test_train.py::TestDataLoading::test_load_data_file_not_found PASSED
tests/test_train.py::TestDataPreparation::test_prepare_data_split_sizes PASSED
tests/test_train.py::TestDataPreparation::test_prepare_data_feature_count PASSED
tests/test_train.py::TestDataPreparation::test_prepare_data_scaling PASSED
tests/test_train.py::TestModelTraining::test_train_model_returns_model PASSED
tests/test_train.py::TestModelTraining::test_model_predictions_shape PASSED
tests/test_train.py::TestModelTraining::test_model_predictions_binary PASSED
tests/test_train.py::TestModelTraining::test_model_accuracy_reasonable PASSED
tests/test_train.py::TestShapeValidation::test_input_output_dimensions PASSED
tests/test_train.py::TestShapeValidation::test_feature_dimension_consistency PASSED

============================= 13 passed in 9.84s =============================
```

#### Linting Output:
```powershell
python -m flake8 src/ api/ --count --exit-zero --max-line-length=100 --statistics
```

---

## 🐳 Task 3: Docker

### 3.1 Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p data models

# Generate dataset and train model
RUN python src/generate_data.py
RUN python src/train.py

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 3.2 Build and Run Commands

```powershell
# Build Docker image
docker build -t mlops-app .

# Run Docker container
docker run -p 8000:8000 mlops-app

# Run training only
docker run mlops-app python src/train.py
```

### 3.3 Push to Docker Hub

```powershell
# Login to Docker Hub
docker login

# Tag image
docker tag mlops-app yourusername/mlops-app:v1

# Push to Docker Hub
docker push yourusername/mlops-app:v1
```

**Docker Hub Repository**: `https://hub.docker.com/r/zayyancpu/mlops`

---

## 🔧 Task 4: Airflow Pipeline

### 4.1 Start Airflow (Docker Compose)

```powershell
# Create required directories
mkdir logs, plugins

# Set Airflow UID (Linux/Mac)
echo "AIRFLOW_UID=$(id -u)" > .env

# Start Airflow
docker-compose up -d

# Access Airflow UI
# URL: http://localhost:8080
# Username: airflow
# Password: airflow
```

### 4.2 DAG Details

The DAG `train_pipeline` includes:
1. **generate_data**: Generates synthetic dataset
2. **load_and_preprocess**: Loads and preprocesses data
3. **train_model**: Trains Random Forest classifier
4. **save_model**: Saves model to disk
5. **log_results**: Logs final metrics

#### DAG Schedule: Daily (`@daily`)

---

## 🌐 Task 5: RESTful API (FastAPI)

### 5.1 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |
| `/model/info` | GET | Model information |

### 5.2 Run API Locally

```powershell
# Start API server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Access API docs
# Swagger UI: http://localhost:8000/docs
# ReDoc: http://localhost:8000/redoc
```

### 5.3 Test API with cURL

```powershell
# Health check
curl http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict `
    -H "Content-Type: application/json" `
    -d '{"age": 35, "income": 75000, "credit_score": 720, "years_employed": 8}'
```

#### Sample Response:
```json
{
    "prediction": 1,
    "probability": 0.8234,
    "loan_status": "APPROVED",
    "message": "Loan application is APPROVED with 82.34% confidence"
}
```

### 5.4 Containerized API

```powershell
# Build API container
docker build -t mlops-api .

# Run API container
docker run -p 8000:8000 mlops-api

# Test API
curl http://localhost:8000/health
```

---

## ☁️ Task 6: AWS EC2 + S3 Deployment

### 6.1 Create S3 Bucket

1. Go to AWS Console → S3
2. Create bucket: `mlops-dataset-bucket`
3. Upload `data/dataset.csv`
4. Configure bucket policy for access

```bash
# AWS CLI commands
aws s3 mb s3://mlops-dataset-bucket
aws s3 cp data/dataset.csv s3://mlops-dataset-bucket/
```

### 6.2 Launch EC2 Instance

1. Go to AWS Console → EC2
2. Launch Instance:
   - AMI: Ubuntu 22.04 LTS
   - Instance type: t2.micro (Free Tier)
   - Security Group: Allow SSH (22) and HTTP (8000)
3. Download key pair (.pem file)

### 6.3 Connect and Deploy

```bash
# SSH into EC2
ssh -i "your-key.pem" ubuntu@<EC2-PUBLIC-IP>

# Update and install Docker
sudo apt update
sudo apt install -y docker.io python3-pip

# Start Docker service
sudo systemctl start docker
sudo systemctl enable docker

# Pull and run Docker image
sudo docker pull yourusername/mlops-api:v1
sudo docker run -d -p 8000:8000 yourusername/mlops-api:v1

# Verify running container
sudo docker ps
```

### 6.4 Access Public API

**Public Endpoint**: `http://<EC2-PUBLIC-IP>:8000`

```bash
# Test from browser or curl
curl http://<EC2-PUBLIC-IP>:8000/health
curl -X POST http://<EC2-PUBLIC-IP>:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"age": 35, "income": 75000, "credit_score": 720, "years_employed": 8}'
```

---

## 📊 Summary of Deliverables

| Task | Deliverable | Status |
|------|-------------|--------|
| 1.1 | Git init + folder structure | ✅ Complete |
| 1.2 | DVC init + dataset tracking | ✅ Complete |
| 1.3 | DVC training pipeline | ✅ Complete |
| 2.1 | GitHub Actions workflow | ✅ Complete |
| 2.2 | Unit tests (13 tests) | ✅ Complete |
| 3.1 | Dockerfile | ✅ Complete |
| 3.2 | Docker Hub push | ⏳ Pending (start Docker) |
| 4.1 | Airflow DAG | ✅ Complete |
| 5.1 | FastAPI endpoints | ✅ Complete |
| 5.2 | Containerized API | ✅ Complete |
| 6.1 | S3 bucket | 📝 Instructions provided |
| 6.2 | EC2 instance | 📝 Instructions provided |
| 6.3 | Deployed API | 📝 Instructions provided |

---

## 🔗 Links

- **GitHub Repository**: `https://github.com/yourusername/mlops-assignment`
- **Docker Hub**: `https://hub.docker.com/r/yourusername/mlops-app`
- **AWS Public Endpoint**: `http://<EC2-PUBLIC-IP>:8000`

---

## 📝 Problems Faced & Solutions

### Problem 1: DVC Command Changed
- **Issue**: `dvc run` command not available in DVC 3.x
- **Fix**: Used `dvc stage add` followed by `dvc repro`

### Problem 2: Windows Path Issues
- **Issue**: Unix-style paths don't work in Windows CMD
- **Fix**: Used `python` instead of `./.venv/Scripts/python.exe` in dvc.yaml

### Problem 3: Git User Not Configured
- **Issue**: `git commit` failed due to missing user config
- **Fix**: Ran `git config user.email` and `git config user.name`

---

## 🎓 Learning Summary

1. **DVC**: Learned to version control large datasets and create reproducible ML pipelines
2. **GitHub Actions**: Implemented CI/CD with automated testing and linting
3. **Docker**: Created containerized applications for consistent environments
4. **Airflow**: Built DAGs for orchestrating ML workflows
5. **FastAPI**: Developed RESTful APIs for ML model inference
6. **AWS**: Deployed ML applications using EC2 and S3

---

## 📧 Contact

**Student Name**: [Your Name]
**Email**: [Your Email]
**Course**: Machine Learning Operations

---

*Last Updated: December 2024*
