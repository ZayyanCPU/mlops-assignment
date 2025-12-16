"""
Dataset Generation Script
Generates a sample dataset for ML training
"""

import pandas as pd
import numpy as np


def generate_dataset(n_samples=1000, random_state=42):
    """
    Generate a synthetic classification dataset
    Features: age, income, credit_score, years_employed
    Target: loan_approved (0 or 1)
    """
    np.random.seed(random_state)
    
    # Generate features
    age = np.random.randint(18, 70, n_samples)
    income = np.random.randint(20000, 150000, n_samples)
    credit_score = np.random.randint(300, 850, n_samples)
    years_employed = np.random.randint(0, 40, n_samples)
    
    # Generate target based on features (simple rule-based)
    # Higher income, credit score, and years employed increase approval chance
    probability = (
        (income / 150000) * 0.3 +
        (credit_score / 850) * 0.4 +
        (years_employed / 40) * 0.2 +
        (age / 70) * 0.1
    )
    
    # Add some noise
    probability = probability + np.random.normal(0, 0.1, n_samples)
    probability = np.clip(probability, 0, 1)
    
    # Convert to binary
    loan_approved = (probability > 0.5).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'credit_score': credit_score,
        'years_employed': years_employed,
        'loan_approved': loan_approved
    })
    
    return df


if __name__ == "__main__":
    # Generate and save dataset
    df = generate_dataset(n_samples=1000)
    df.to_csv('data/dataset.csv', index=False)
    print(f"Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nClass distribution:")
    print(df['loan_approved'].value_counts())
    print(f"\nFirst 5 rows:")
    print(df.head())
