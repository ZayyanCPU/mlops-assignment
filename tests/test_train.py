"""
Unit Tests for Training Pipeline
Tests data loading, model training, and shape validation
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.train import load_data, prepare_data, train_model
from src.generate_data import generate_dataset


class TestDataLoading:
    """Tests for data loading functionality"""
    
    def test_generate_dataset_shape(self):
        """Test that generated dataset has correct shape"""
        df = generate_dataset(n_samples=100)
        assert df.shape[0] == 100
        assert df.shape[1] == 5
    
    def test_generate_dataset_columns(self):
        """Test that dataset has expected columns"""
        df = generate_dataset(n_samples=50)
        expected_columns = ['age', 'income', 'credit_score', 
                          'years_employed', 'loan_approved']
        assert list(df.columns) == expected_columns
    
    def test_generate_dataset_target_values(self):
        """Test that target contains only binary values"""
        df = generate_dataset(n_samples=100)
        unique_values = df['loan_approved'].unique()
        assert set(unique_values).issubset({0, 1})
    
    def test_load_data_file_not_found(self):
        """Test that load_data raises error for missing file"""
        with pytest.raises(FileNotFoundError):
            load_data('nonexistent/path/data.csv')


class TestDataPreparation:
    """Tests for data preparation functionality"""
    
    @pytest.fixture
    def sample_df(self):
        """Create sample dataframe for testing"""
        return generate_dataset(n_samples=100)
    
    def test_prepare_data_split_sizes(self, sample_df):
        """Test that data is split correctly (80/20)"""
        X_train, X_test, y_train, y_test, _ = prepare_data(sample_df)
        
        total = len(X_train) + len(X_test)
        assert len(X_train) == int(total * 0.8)
        assert len(X_test) == int(total * 0.2)
    
    def test_prepare_data_feature_count(self, sample_df):
        """Test that correct number of features are prepared"""
        X_train, X_test, _, _, _ = prepare_data(sample_df)
        
        # Should have 4 features (excluding target)
        assert X_train.shape[1] == 4
        assert X_test.shape[1] == 4
    
    def test_prepare_data_scaling(self, sample_df):
        """Test that features are scaled properly"""
        X_train, _, _, _, _ = prepare_data(sample_df)
        
        # After StandardScaler, mean should be close to 0
        means = np.mean(X_train, axis=0)
        for mean in means:
            assert abs(mean) < 0.1


class TestModelTraining:
    """Tests for model training functionality"""
    
    @pytest.fixture
    def training_data(self):
        """Create training data for model tests"""
        df = generate_dataset(n_samples=200)
        return prepare_data(df)
    
    def test_train_model_returns_model(self, training_data):
        """Test that train_model returns a fitted model"""
        X_train, _, y_train, _, _ = training_data
        model = train_model(X_train, y_train)
        
        assert model is not None
        assert hasattr(model, 'predict')
    
    def test_model_predictions_shape(self, training_data):
        """Test that model predictions have correct shape"""
        X_train, X_test, y_train, _, _ = training_data
        model = train_model(X_train, y_train)
        
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
    
    def test_model_predictions_binary(self, training_data):
        """Test that model predictions are binary"""
        X_train, X_test, y_train, _, _ = training_data
        model = train_model(X_train, y_train)
        
        predictions = model.predict(X_test)
        unique_preds = set(predictions)
        assert unique_preds.issubset({0, 1})
    
    def test_model_accuracy_reasonable(self, training_data):
        """Test that model achieves reasonable accuracy"""
        X_train, X_test, y_train, y_test, _ = training_data
        model = train_model(X_train, y_train)
        
        predictions = model.predict(X_test)
        accuracy = np.mean(predictions == y_test)
        
        # Model should achieve at least 60% accuracy
        assert accuracy >= 0.6


class TestShapeValidation:
    """Tests for validating data and model shapes"""
    
    def test_input_output_dimensions(self):
        """Test that input/output dimensions are consistent"""
        df = generate_dataset(n_samples=100)
        X_train, X_test, y_train, y_test, _ = prepare_data(df)
        
        assert X_train.shape[0] == len(y_train)
        assert X_test.shape[0] == len(y_test)
    
    def test_feature_dimension_consistency(self):
        """Test that feature dimensions are consistent between train/test"""
        df = generate_dataset(n_samples=100)
        X_train, X_test, _, _, _ = prepare_data(df)
        
        assert X_train.shape[1] == X_test.shape[1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
