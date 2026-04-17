"""Data generation and processing utilities for User Behavior Analytics."""

import hashlib
import random
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from ..utils import hash_identifier, anonymize_ip


class UBADataGenerator:
    """Generate synthetic User Behavior Analytics data for research purposes."""
    
    def __init__(self, config: DictConfig):
        """Initialize data generator.
        
        Args:
            config: Configuration object containing data generation parameters
        """
        self.config = config
        self.data_config = config.data.synthetic_data
        self.privacy_config = config.data.privacy
        
        # Set random seed for reproducibility
        np.random.seed(self.data_config.random_state)
        random.seed(self.data_config.random_state)
        
        # Define departments and locations
        self.departments = [
            "Engineering", "Sales", "Marketing", "HR", "Finance", 
            "Operations", "Legal", "IT", "Customer Support"
        ]
        self.locations = [
            "New York", "San Francisco", "London", "Tokyo", "Sydney",
            "Toronto", "Berlin", "Singapore", "Remote"
        ]
        self.device_types = ["Desktop", "Laptop", "Mobile", "Tablet"]
        
    def generate_user_profiles(self, n_users: int) -> pd.DataFrame:
        """Generate user profiles with roles and characteristics.
        
        Args:
            n_users: Number of users to generate
            
        Returns:
            DataFrame with user profiles
        """
        user_ids = [f"user_{i:04d}" for i in range(n_users)]
        
        # Hash user IDs for privacy
        if self.privacy_config.hash_identifiers:
            user_ids = [hash_identifier(uid) for uid in user_ids]
        
        profiles = pd.DataFrame({
            "user_id": user_ids,
            "department": np.random.choice(self.departments, n_users),
            "location": np.random.choice(self.locations, n_users),
            "role_level": np.random.choice(["Junior", "Mid", "Senior", "Manager"], n_users),
            "is_admin": np.random.choice([True, False], n_users, p=[0.1, 0.9]),
            "risk_level": np.random.choice(["Low", "Medium", "High"], n_users, p=[0.7, 0.25, 0.05])
        })
        
        return profiles
    
    def generate_session_data(self, user_profiles: pd.DataFrame, n_sessions: int) -> pd.DataFrame:
        """Generate user session data.
        
        Args:
            user_profiles: DataFrame with user profile information
            n_sessions: Number of sessions to generate
            
        Returns:
            DataFrame with session data
        """
        sessions = []
        n_users = len(user_profiles)
        
        for i in range(n_sessions):
            user_idx = np.random.randint(0, n_users)
            user_profile = user_profiles.iloc[user_idx]
            
            # Generate session timestamp (last 30 days)
            days_ago = np.random.randint(0, 30)
            hours_ago = np.random.randint(0, 24)
            minutes_ago = np.random.randint(0, 60)
            
            timestamp = datetime.now(timezone.utc) - timedelta(
                days=days_ago, hours=hours_ago, minutes=minutes_ago
            )
            
            # Determine if this is an anomalous session
            is_anomaly = self._should_be_anomaly(user_profile)
            
            # Generate session features
            session_features = self._generate_session_features(user_profile, is_anomaly)
            
            session = {
                "session_id": f"session_{i:06d}",
                "user_id": user_profile["user_id"],
                "timestamp": timestamp,
                "login_duration": session_features["login_duration"],
                "files_accessed": session_features["files_accessed"],
                "failed_logins": session_features["failed_logins"],
                "bytes_transferred": session_features["bytes_transferred"],
                "pages_viewed": session_features["pages_viewed"],
                "ip_address": session_features["ip_address"],
                "user_agent": session_features["user_agent"],
                "device_type": session_features["device_type"],
                "department": user_profile["department"],
                "location": user_profile["location"],
                "role_level": user_profile["role_level"],
                "is_admin": user_profile["is_admin"],
                "risk_level": user_profile["risk_level"],
                "hour_of_day": timestamp.hour,
                "day_of_week": timestamp.weekday(),
                "is_weekend": timestamp.weekday() >= 5,
                "is_after_hours": timestamp.hour < 8 or timestamp.hour > 18,
                "is_anomaly": is_anomaly
            }
            
            sessions.append(session)
        
        return pd.DataFrame(sessions)
    
    def _should_be_anomaly(self, user_profile: pd.Series) -> bool:
        """Determine if a session should be anomalous based on user profile.
        
        Args:
            user_profile: User profile information
            
        Returns:
            True if session should be anomalous
        """
        base_anomaly_rate = self.data_config.anomaly_ratio
        
        # Adjust anomaly rate based on user characteristics
        if user_profile["risk_level"] == "High":
            base_anomaly_rate *= 3
        elif user_profile["risk_level"] == "Medium":
            base_anomaly_rate *= 1.5
        
        if user_profile["is_admin"]:
            base_anomaly_rate *= 2
        
        return np.random.random() < base_anomaly_rate
    
    def _generate_session_features(self, user_profile: pd.Series, is_anomaly: bool) -> Dict:
        """Generate session features based on user profile and anomaly status.
        
        Args:
            user_profile: User profile information
            is_anomaly: Whether this session should be anomalous
            
        Returns:
            Dictionary of session features
        """
        if is_anomaly:
            # Generate anomalous session features
            login_duration = np.random.exponential(120)  # Longer sessions
            files_accessed = np.random.poisson(50)  # More files
            failed_logins = np.random.poisson(3)  # More failed logins
            bytes_transferred = np.random.exponential(1000000)  # More data
            pages_viewed = np.random.poisson(100)  # More pages
        else:
            # Generate normal session features
            login_duration = np.random.exponential(30)  # Normal duration
            files_accessed = np.random.poisson(10)  # Normal file access
            failed_logins = np.random.poisson(0.5)  # Few failed logins
            bytes_transferred = np.random.exponential(100000)  # Normal data
            pages_viewed = np.random.poisson(20)  # Normal pages
        
        # Generate IP address
        ip_address = f"{np.random.randint(1, 255)}.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}"
        if self.privacy_config.anonymize_ips:
            ip_address = anonymize_ip(ip_address)
        
        # Generate user agent
        user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Mozilla/5.0 (iPhone; CPU iPhone OS 14_7_1 like Mac OS X) AppleWebKit/605.1.15"
        ]
        user_agent = np.random.choice(user_agents)
        
        return {
            "login_duration": max(1, login_duration),
            "files_accessed": max(0, files_accessed),
            "failed_logins": max(0, failed_logins),
            "bytes_transferred": max(0, bytes_transferred),
            "pages_viewed": max(0, pages_viewed),
            "ip_address": ip_address,
            "user_agent": user_agent,
            "device_type": np.random.choice(self.device_types)
        }
    
    def generate_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate complete UBA dataset.
        
        Returns:
            Tuple of (user_profiles, session_data) DataFrames
        """
        # Generate user profiles
        user_profiles = self.generate_user_profiles(self.data_config.n_users)
        
        # Generate session data
        session_data = self.generate_session_data(user_profiles, self.data_config.n_sessions)
        
        return user_profiles, session_data


class UBADataProcessor:
    """Process and prepare UBA data for modeling."""
    
    def __init__(self, config: DictConfig):
        """Initialize data processor.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.feature_config = config.data.features
        self.preprocessing_config = config.data.preprocessing
        
    def prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for modeling.
        
        Args:
            data: Raw session data
            
        Returns:
            Processed data with engineered features
        """
        df = data.copy()
        
        # Add derived features
        df = self._add_derived_features(df)
        
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Encode categorical variables
        df = self._encode_categorical_features(df)
        
        return df
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features to the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional derived features
        """
        # Session intensity (files per minute)
        df["session_intensity"] = df["files_accessed"] / (df["login_duration"] + 1)
        
        # Data transfer rate (bytes per minute)
        df["transfer_rate"] = df["bytes_transferred"] / (df["login_duration"] + 1)
        
        # Page view rate (pages per minute)
        df["page_rate"] = df["pages_viewed"] / (df["login_duration"] + 1)
        
        # Failed login ratio
        df["failed_login_ratio"] = df["failed_logins"] / (df["failed_logins"] + 1)
        
        # Time-based features
        df["is_morning"] = (df["hour_of_day"] >= 6) & (df["hour_of_day"] < 12)
        df["is_afternoon"] = (df["hour_of_day"] >= 12) & (df["hour_of_day"] < 18)
        df["is_evening"] = (df["hour_of_day"] >= 18) & (df["hour_of_day"] < 22)
        df["is_night"] = (df["hour_of_day"] >= 22) | (df["hour_of_day"] < 6)
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing values handled
        """
        if self.preprocessing_config.handle_missing == "drop":
            df = df.dropna()
        elif self.preprocessing_config.handle_missing == "fill":
            # Fill numerical columns with median
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
            
            # Fill categorical columns with mode
            categorical_cols = df.select_dtypes(include=["object"]).columns
            for col in categorical_cols:
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
        
        return df
    
    def _encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded categorical features
        """
        if self.preprocessing_config.encoding == "onehot":
            categorical_cols = self.feature_config.categorical
            df = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols)
        
        return df
    
    def split_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/validation/test sets.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Tuple of (train, validation, test) DataFrames
        """
        splits_config = self.config.data.splits
        
        if splits_config.time_based:
            # Time-based split
            data_sorted = data.sort_values("timestamp")
            n_total = len(data_sorted)
            
            train_end = int(n_total * splits_config.train_ratio)
            val_end = int(n_total * (splits_config.train_ratio + splits_config.val_ratio))
            
            train_data = data_sorted.iloc[:train_end]
            val_data = data_sorted.iloc[train_end:val_end]
            test_data = data_sorted.iloc[val_end:]
        else:
            # Random split
            data_shuffled = data.sample(frac=1, random_state=42)
            n_total = len(data_shuffled)
            
            train_end = int(n_total * splits_config.train_ratio)
            val_end = int(n_total * (splits_config.train_ratio + splits_config.val_ratio))
            
            train_data = data_shuffled.iloc[:train_end]
            val_data = data_shuffled.iloc[train_end:val_end]
            test_data = data_shuffled.iloc[val_end:]
        
        return train_data, val_data, test_data
