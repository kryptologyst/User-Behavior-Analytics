# User Behavior Analytics - Security Research Project

## DISCLAIMER

**IMPORTANT: This is a defensive security research and educational project only.**

- This project is designed for **research and educational purposes** only
- It demonstrates **defensive** User Behavior Analytics techniques
- **NOT intended for production security operations** or exploitation
- Results may be **inaccurate** and should not be used for real security decisions
- This is **NOT a SOC tool** or production-ready security system
- Use only in controlled, educational environments

## Overview

This project implements User Behavior Analytics (UBA) for detecting anomalous user activities that might indicate insider threats, account compromise, or policy violations. The system analyzes user session patterns, peer group behaviors, and temporal patterns to identify potentially suspicious activities.

## Features

- **Session Analysis**: Track user login patterns, file access, and activity duration
- **Peer Group Baselines**: Compare user behavior against role-based peer groups
- **Anomaly Detection**: Multiple algorithms including clustering, autoencoders, and isolation forests
- **Drift Detection**: Monitor for changes in user behavior patterns over time
- **Explainable AI**: SHAP analysis and rule-based explanations for detected anomalies
- **Interactive Demo**: Streamlit-based interface for exploring UBA capabilities

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/User-Behavior-Analytics.git
cd User-Behavior-Analytics

# Install dependencies
pip install -e .

# Install development dependencies (optional)
pip install -e ".[dev]"
```

### Basic Usage

```python
from src.models.anomaly_detector import UBAAnomalyDetector
from src.data.synthetic_data import generate_uba_dataset

# Generate synthetic user behavior data
data = generate_uba_dataset(n_users=1000, n_sessions=10000)

# Initialize anomaly detector
detector = UBAAnomalyDetector()

# Train the model
detector.fit(data)

# Detect anomalies
anomalies = detector.predict(data)
```

### Running the Demo

```bash
# Start the Streamlit demo
streamlit run demo/app.py
```

## Dataset Schema

The system expects user behavior data with the following schema:

```python
{
    'user_id': str,           # Unique user identifier (hashed)
    'session_id': str,        # Unique session identifier
    'timestamp': datetime,    # Session start time
    'login_duration': float,  # Session duration in minutes
    'files_accessed': int,    # Number of files accessed
    'failed_logins': int,    # Number of failed login attempts
    'ip_address': str,       # IP address (hashed)
    'user_agent': str,       # Browser/device information
    'department': str,       # User department/role
    'location': str,         # Geographic location
    'is_weekend': bool,      # Whether session occurred on weekend
    'is_after_hours': bool,  # Whether session occurred after business hours
}
```

## Models

### Baseline Models
- **K-Means Clustering**: Groups users into normal/abnormal clusters
- **Isolation Forest**: Detects outliers in user behavior patterns
- **One-Class SVM**: Learns normal behavior boundaries

### Advanced Models
- **Autoencoder**: Deep learning approach for anomaly detection
- **Peer Group Analysis**: Role-based behavioral baselines
- **Temporal Pattern Analysis**: Time-series anomaly detection

## Evaluation Metrics

- **AUCPR**: Area Under Precision-Recall Curve
- **Precision@K**: Precision for top-K most anomalous sessions
- **Alert Workload**: Number of alerts per 1000 sessions
- **Drift Sensitivity**: Ability to detect behavioral changes
- **False Positive Rate**: At target true positive rates

## Configuration

The system uses YAML configuration files in the `configs/` directory:

- `configs/default.yaml`: Default configuration
- `configs/models.yaml`: Model-specific parameters
- `configs/data.yaml`: Data processing parameters

## Limitations

- **Synthetic Data**: Uses generated data for demonstration purposes
- **Limited Scope**: Focuses on basic user behavior patterns
- **No Real-time Processing**: Batch processing only
- **Educational Purpose**: Not suitable for production security operations

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Contact

For questions or issues, please open a GitHub issue or contact the research team.
# User-Behavior-Analytics
