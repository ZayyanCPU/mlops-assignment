"""
Airflow DAG for ML Training Pipeline
This DAG orchestrates the complete ML training workflow
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import logging

# Configure logging
logger = logging.getLogger(__name__)

# Default arguments for DAG
default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'start_date': datetime(2024, 1, 1),
}

# Data paths
DATA_PATH = '/opt/airflow/data/dataset.csv'
MODEL_PATH = '/opt/airflow/models/model.pkl'


def generate_data(**kwargs):
    """Task 1: Generate or load dataset"""
    logger.info("Starting data generation...")
    
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic data
    age = np.random.randint(18, 70, n_samples)
    income = np.random.randint(20000, 150000, n_samples)
    credit_score = np.random.randint(300, 850, n_samples)
    years_employed = np.random.randint(0, 40, n_samples)
    
    # Generate target
    probability = (
        (income / 150000) * 0.3 +
        (credit_score / 850) * 0.4 +
        (years_employed / 40) * 0.2 +
        (age / 70) * 0.1
    )
    probability = probability + np.random.normal(0, 0.1, n_samples)
    probability = np.clip(probability, 0, 1)
    loan_approved = (probability > 0.5).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'credit_score': credit_score,
        'years_employed': years_employed,
        'loan_approved': loan_approved
    })
    
    # Save to CSV
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    
    logger.info(f"Dataset generated with shape: {df.shape}")
    logger.info(f"Dataset saved to: {DATA_PATH}")
    
    return DATA_PATH


def load_and_preprocess_data(**kwargs):
    """Task 2: Load and preprocess data"""
    logger.info("Loading and preprocessing data...")
    
    # Load data
    df = pd.read_csv(DATA_PATH)
    logger.info(f"Loaded dataset with shape: {df.shape}")
    
    # Separate features and target
    X = df.drop('loan_approved', axis=1)
    y = df['loan_approved']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Push data to XCom for next task
    ti = kwargs['ti']
    ti.xcom_push(key='X_train', value=X_train_scaled.tolist())
    ti.xcom_push(key='X_test', value=X_test_scaled.tolist())
    ti.xcom_push(key='y_train', value=y_train.tolist())
    ti.xcom_push(key='y_test', value=y_test.tolist())
    
    # Save scaler
    joblib.dump(scaler, '/opt/airflow/models/scaler.pkl')
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Testing samples: {len(X_test)}")
    
    return "Data preprocessed successfully"


def train_model(**kwargs):
    """Task 3: Train the ML model"""
    logger.info("Starting model training...")
    
    ti = kwargs['ti']
    
    # Pull data from XCom
    X_train = np.array(ti.xcom_pull(key='X_train', task_ids='load_and_preprocess'))
    y_train = np.array(ti.xcom_pull(key='y_train', task_ids='load_and_preprocess'))
    X_test = np.array(ti.xcom_pull(key='X_test', task_ids='load_and_preprocess'))
    y_test = np.array(ti.xcom_pull(key='y_test', task_ids='load_and_preprocess'))
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    logger.info("Model training completed!")
    
    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    logger.info(f"Model Accuracy: {accuracy:.4f}")
    
    # Push metrics to XCom
    ti.xcom_push(key='accuracy', value=accuracy)
    
    return model


def save_model(**kwargs):
    """Task 4: Save the trained model"""
    logger.info("Saving trained model...")
    
    ti = kwargs['ti']
    
    # Recreate and train model (since model object can't be passed via XCom)
    X_train = np.array(ti.xcom_pull(key='X_train', task_ids='load_and_preprocess'))
    y_train = np.array(ti.xcom_pull(key='y_train', task_ids='load_and_preprocess'))
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Load scaler
    scaler = joblib.load('/opt/airflow/models/scaler.pkl')
    
    # Save model with scaler
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_names': ['age', 'income', 'credit_score', 'years_employed']
    }
    
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model_data, MODEL_PATH)
    
    logger.info(f"Model saved to: {MODEL_PATH}")
    
    return MODEL_PATH


def log_results(**kwargs):
    """Task 5: Log training results"""
    ti = kwargs['ti']
    
    accuracy = ti.xcom_pull(key='accuracy', task_ids='train_model')
    
    logger.info("="*50)
    logger.info("TRAINING PIPELINE COMPLETED")
    logger.info("="*50)
    logger.info(f"Model Accuracy: {accuracy:.4f}")
    logger.info(f"Model saved to: {MODEL_PATH}")
    logger.info(f"Data path: {DATA_PATH}")
    logger.info("="*50)
    
    return f"Pipeline completed with accuracy: {accuracy:.4f}"


# Define the DAG
with DAG(
    dag_id='train_pipeline',
    default_args=default_args,
    description='ML Training Pipeline DAG',
    schedule_interval='@daily',
    catchup=False,
    tags=['ml', 'training', 'mlops'],
) as dag:
    
    # Task 1: Generate/Load Data
    task_generate_data = PythonOperator(
        task_id='generate_data',
        python_callable=generate_data,
        provide_context=True,
    )
    
    # Task 2: Load and Preprocess
    task_preprocess = PythonOperator(
        task_id='load_and_preprocess',
        python_callable=load_and_preprocess_data,
        provide_context=True,
    )
    
    # Task 3: Train Model
    task_train = PythonOperator(
        task_id='train_model',
        python_callable=train_model,
        provide_context=True,
    )
    
    # Task 4: Save Model
    task_save = PythonOperator(
        task_id='save_model',
        python_callable=save_model,
        provide_context=True,
    )
    
    # Task 5: Log Results
    task_log = PythonOperator(
        task_id='log_results',
        python_callable=log_results,
        provide_context=True,
    )
    
    # Define task dependencies
    task_generate_data >> task_preprocess >> task_train >> task_save >> task_log
