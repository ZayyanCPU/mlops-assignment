"""
Training Script for ML Model
Loads dataset, trains a classifier, and saves the model
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


def load_data(data_path='data/dataset.csv'):
    """Load the dataset from CSV file"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with shape: {df.shape}")
    return df


def prepare_data(df):
    """Prepare features and target for training"""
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
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_model(X_train, y_train):
    """Train a Random Forest classifier"""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("Model training completed!")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print(f"\n{'='*50}")
    print("MODEL EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    return accuracy


def save_model(model, scaler, model_path='models/model.pkl'):
    """Save model and scaler to disk"""
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    # Save model and scaler together
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_names': ['age', 'income', 'credit_score', 'years_employed']
    }
    
    joblib.dump(model_data, model_path)
    print(f"\nModel saved to: {model_path}")


def main():
    """Main training pipeline"""
    print("="*50)
    print("ML TRAINING PIPELINE")
    print("="*50)
    
    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    df = load_data()
    
    # Step 2: Prepare data
    print("\n[Step 2] Preparing data...")
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Step 3: Train model
    print("\n[Step 3] Training model...")
    model = train_model(X_train, y_train)
    
    # Step 4: Evaluate model
    print("\n[Step 4] Evaluating model...")
    accuracy = evaluate_model(model, X_test, y_test)
    
    # Step 5: Save model
    print("\n[Step 5] Saving model...")
    save_model(model, scaler)
    
    print("\n" + "="*50)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*50)
    
    return accuracy


if __name__ == "__main__":
    main()
