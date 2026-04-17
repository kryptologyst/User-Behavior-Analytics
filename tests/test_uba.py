"""Test suite for User Behavior Analytics."""

import pytest
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.data import UBADataGenerator, UBADataProcessor
from src.models import create_anomaly_detector
from src.eval import UBAEvaluator
from src.utils import set_seed, get_device, hash_identifier, anonymize_ip


class TestUBADataGenerator:
    """Test cases for UBA data generator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = OmegaConf.create({
            'data': {
                'synthetic_data': {
                    'n_users': 100,
                    'n_sessions': 1000,
                    'n_features': 10,
                    'anomaly_ratio': 0.1,
                    'random_state': 42
                },
                'privacy': {
                    'hash_identifiers': True,
                    'anonymize_ips': True,
                    'remove_pii': True,
                    'synthetic_only': True
                }
            }
        })
        self.generator = UBADataGenerator(self.config)
    
    def test_generate_user_profiles(self):
        """Test user profile generation."""
        profiles = self.generator.generate_user_profiles(50)
        
        assert len(profiles) == 50
        assert 'user_id' in profiles.columns
        assert 'department' in profiles.columns
        assert 'location' in profiles.columns
        assert 'role_level' in profiles.columns
        assert 'is_admin' in profiles.columns
        assert 'risk_level' in profiles.columns
    
    def test_generate_session_data(self):
        """Test session data generation."""
        profiles = self.generator.generate_user_profiles(50)
        sessions = self.generator.generate_session_data(profiles, 500)
        
        assert len(sessions) == 500
        assert 'session_id' in sessions.columns
        assert 'user_id' in sessions.columns
        assert 'timestamp' in sessions.columns
        assert 'login_duration' in sessions.columns
        assert 'files_accessed' in sessions.columns
        assert 'failed_logins' in sessions.columns
        assert 'is_anomaly' in sessions.columns
    
    def test_generate_dataset(self):
        """Test complete dataset generation."""
        profiles, sessions = self.generator.generate_dataset()
        
        assert len(profiles) == 100
        assert len(sessions) == 1000
        assert sessions['is_anomaly'].mean() > 0
        assert sessions['is_anomaly'].mean() < 0.3  # Should be around 0.1


class TestUBADataProcessor:
    """Test cases for UBA data processor."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = OmegaConf.create({
            'data': {
                'features': {
                    'numerical': ['login_duration', 'files_accessed', 'failed_logins'],
                    'categorical': ['department', 'location'],
                    'temporal': ['hour_of_day', 'day_of_week', 'is_weekend']
                },
                'splits': {
                    'train_ratio': 0.7,
                    'val_ratio': 0.15,
                    'test_ratio': 0.15,
                    'time_based': True,
                    'entity_aware': True
                },
                'preprocessing': {
                    'scaling': 'standard',
                    'encoding': 'onehot',
                    'handle_missing': 'drop'
                }
            }
        })
        self.processor = UBADataProcessor(self.config)
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'user_id': ['user1', 'user2', 'user3', 'user4', 'user5'],
            'login_duration': [30, 45, 20, 60, 25],
            'files_accessed': [10, 15, 5, 20, 8],
            'failed_logins': [0, 1, 0, 2, 0],
            'department': ['Engineering', 'Sales', 'Marketing', 'Engineering', 'Sales'],
            'location': ['NYC', 'SF', 'LA', 'NYC', 'SF'],
            'hour_of_day': [9, 14, 16, 8, 10],
            'day_of_week': [0, 1, 2, 3, 4],
            'is_weekend': [False, False, False, False, False],
            'timestamp': pd.date_range('2023-01-01', periods=5, freq='D')
        })
    
    def test_prepare_features(self):
        """Test feature preparation."""
        processed = self.processor.prepare_features(self.sample_data)
        
        assert len(processed) == len(self.sample_data)
        assert 'session_intensity' in processed.columns
        assert 'transfer_rate' in processed.columns
        assert 'page_rate' in processed.columns
        assert 'failed_login_ratio' in processed.columns
    
    def test_split_data(self):
        """Test data splitting."""
        train, val, test = self.processor.split_data(self.sample_data)
        
        assert len(train) + len(val) + len(test) == len(self.sample_data)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0


class TestAnomalyDetectors:
    """Test cases for anomaly detection models."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = OmegaConf.create({
            'models': {
                'kmeans': {
                    'n_clusters': 2,
                    'random_state': 42,
                    'max_iter': 300,
                    'tol': 1e-4
                },
                'isolation_forest': {
                    'n_estimators': 100,
                    'contamination': 0.1,
                    'random_state': 42,
                    'max_samples': 'auto',
                    'max_features': 1.0
                },
                'one_class_svm': {
                    'kernel': 'rbf',
                    'gamma': 'scale',
                    'nu': 0.1
                },
                'autoencoder': {
                    'input_dim': 5,
                    'hidden_dims': [32, 16],
                    'latent_dim': 8,
                    'learning_rate': 0.001,
                    'epochs': 10,
                    'batch_size': 32,
                    'validation_split': 0.2
                }
            },
            'system': {
                'device': 'cpu'
            }
        })
        
        # Create sample data
        np.random.seed(42)
        self.X_train = np.random.randn(100, 5)
        self.X_test = np.random.randn(50, 5)
    
    def test_kmeans_detector(self):
        """Test K-Means anomaly detector."""
        detector = create_anomaly_detector('kmeans', self.config)
        detector.fit(self.X_train)
        
        scores = detector.predict(self.X_test)
        assert len(scores) == len(self.X_test)
        assert all(0 <= score <= 1 for score in scores)
    
    def test_isolation_forest_detector(self):
        """Test Isolation Forest anomaly detector."""
        detector = create_anomaly_detector('isolation_forest', self.config)
        detector.fit(self.X_train)
        
        scores = detector.predict(self.X_test)
        assert len(scores) == len(self.X_test)
        assert all(0 <= score <= 1 for score in scores)
    
    def test_one_class_svm_detector(self):
        """Test One-Class SVM anomaly detector."""
        detector = create_anomaly_detector('one_class_svm', self.config)
        detector.fit(self.X_train)
        
        scores = detector.predict(self.X_test)
        assert len(scores) == len(self.X_test)
        assert all(0 <= score <= 1 for score in scores)
    
    def test_autoencoder_detector(self):
        """Test Autoencoder anomaly detector."""
        detector = create_anomaly_detector('autoencoder', self.config)
        detector.fit(self.X_train)
        
        scores = detector.predict(self.X_test)
        assert len(scores) == len(self.X_test)
        assert all(0 <= score <= 1 for score in scores)


class TestUBAEvaluator:
    """Test cases for UBA evaluator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = OmegaConf.create({
            'evaluation': {
                'metrics': ['aucpr', 'precision_at_k', 'fpr_at_tpr'],
                'k_values': [10, 50],
                'tpr_thresholds': [0.8, 0.9]
            }
        })
        self.evaluator = UBAEvaluator(self.config)
        
        # Create sample data
        np.random.seed(42)
        self.y_true = np.random.randint(0, 2, 100)
        self.y_scores = np.random.rand(100)
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        metrics = self.evaluator.evaluate_model(self.y_true, self.y_scores)
        
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'aucpr' in metrics
        assert 'auroc' in metrics
        assert 'precision_at_10' in metrics
        assert 'precision_at_50' in metrics
    
    def test_calculate_classification_metrics(self):
        """Test classification metrics calculation."""
        y_pred = (self.y_scores > 0.5).astype(int)
        metrics = self.evaluator._calculate_classification_metrics(self.y_true, y_pred)
        
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'accuracy' in metrics
        assert 'specificity' in metrics


class TestUtils:
    """Test cases for utility functions."""
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        val1 = np.random.rand()
        
        set_seed(42)
        val2 = np.random.rand()
        
        assert val1 == val2
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device('cpu')
        assert str(device) == 'cpu'
    
    def test_hash_identifier(self):
        """Test identifier hashing."""
        original = "test_user_123"
        hashed = hash_identifier(original)
        
        assert len(hashed) == 16
        assert hashed != original
        assert hash_identifier(original) == hashed  # Deterministic
    
    def test_anonymize_ip(self):
        """Test IP anonymization."""
        ip = "192.168.1.100"
        anonymized = anonymize_ip(ip)
        
        assert anonymized == "192.168.1.xxx"
        
        # Test invalid IP
        invalid_ip = "invalid"
        anonymized_invalid = anonymize_ip(invalid_ip)
        assert anonymized_invalid == "xxx.xxx.xxx.xxx"


if __name__ == "__main__":
    pytest.main([__file__])
