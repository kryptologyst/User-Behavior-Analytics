"""Main application script for User Behavior Analytics."""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.data import UBADataGenerator, UBADataProcessor
from src.eval import UBAEvaluator
from src.models import create_anomaly_detector
from src.utils import (
    get_device, load_config, merge_configs, set_seed, setup_logging,
    validate_config, Timer
)
from src.viz import UBAVisualizer


class UBAApplication:
    """Main application class for User Behavior Analytics."""
    
    def __init__(self, config_path: str):
        """Initialize UBA application.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = load_config(config_path)
        validate_config(self.config)
        
        # Setup logging
        self.logger = setup_logging(self.config)
        
        # Set random seed
        set_seed(self.config.system.seed)
        
        # Initialize components
        self.data_generator = UBADataGenerator(self.config)
        self.data_processor = UBADataProcessor(self.config)
        self.evaluator = UBAEvaluator(self.config)
        self.visualizer = UBAVisualizer(self.config)
        
        # Data storage
        self.user_profiles: Optional[pd.DataFrame] = None
        self.session_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        self.train_data: Optional[pd.DataFrame] = None
        self.val_data: Optional[pd.DataFrame] = None
        self.test_data: Optional[pd.DataFrame] = None
        
        # Model storage
        self.models: Dict[str, any] = {}
        self.predictions: Dict[str, np.ndarray] = {}
        self.metrics: Dict[str, Dict[str, float]] = {}
        
        self.logger.info("UBA Application initialized successfully")
    
    def generate_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate synthetic UBA dataset.
        
        Returns:
            Tuple of (user_profiles, session_data)
        """
        with Timer("Data Generation"):
            self.user_profiles, self.session_data = self.data_generator.generate_dataset()
            
            self.logger.info(f"Generated {len(self.user_profiles)} user profiles")
            self.logger.info(f"Generated {len(self.session_data)} sessions")
            self.logger.info(f"Anomaly rate: {self.session_data['is_anomaly'].mean():.3f}")
        
        return self.user_profiles, self.session_data
    
    def process_data(self) -> pd.DataFrame:
        """Process and prepare data for modeling.
        
        Returns:
            Processed DataFrame
        """
        if self.session_data is None:
            raise ValueError("Session data must be generated first")
        
        with Timer("Data Processing"):
            self.processed_data = self.data_processor.prepare_features(self.session_data)
            
            # Split data
            self.train_data, self.val_data, self.test_data = self.data_processor.split_data(
                self.processed_data
            )
            
            self.logger.info(f"Processed data shape: {self.processed_data.shape}")
            self.logger.info(f"Train/Val/Test split: {len(self.train_data)}/{len(self.val_data)}/{len(self.test_data)}")
        
        return self.processed_data
    
    def train_models(self) -> Dict[str, any]:
        """Train all anomaly detection models.
        
        Returns:
            Dictionary of trained models
        """
        if self.train_data is None:
            raise ValueError("Data must be processed first")
        
        # Get feature columns (exclude metadata)
        feature_columns = self.train_data.select_dtypes(include=[np.number]).columns.tolist()
        feature_columns = [col for col in feature_columns if col not in ['is_anomaly']]
        
        X_train = self.train_data[feature_columns]
        
        # Train each model
        model_names = ["kmeans", "isolation_forest", "one_class_svm", "autoencoder", "ensemble"]
        
        for model_name in model_names:
            with Timer(f"Training {model_name}"):
                try:
                    model = create_anomaly_detector(model_name, self.config)
                    model.fit(X_train)
                    self.models[model_name] = model
                    self.logger.info(f"Successfully trained {model_name}")
                except Exception as e:
                    self.logger.error(f"Failed to train {model_name}: {str(e)}")
        
        return self.models
    
    def evaluate_models(self) -> Dict[str, Dict[str, float]]:
        """Evaluate all trained models.
        
        Returns:
            Dictionary of evaluation metrics for each model
        """
        if not self.models or self.test_data is None:
            raise ValueError("Models must be trained and test data must be available")
        
        # Get feature columns
        feature_columns = self.test_data.select_dtypes(include=[np.number]).columns.tolist()
        feature_columns = [col for col in feature_columns if col not in ['is_anomaly']]
        
        X_test = self.test_data[feature_columns]
        y_test = self.test_data['is_anomaly']
        
        for model_name, model in self.models.items():
            with Timer(f"Evaluating {model_name}"):
                try:
                    # Get predictions
                    y_scores = model.predict(X_test)
                    self.predictions[model_name] = y_scores
                    
                    # Calculate metrics
                    metrics = self.evaluator.evaluate_model(y_test, y_scores)
                    self.metrics[model_name] = metrics
                    
                    self.logger.info(f"Successfully evaluated {model_name}")
                    self.logger.info(f"AUCPR: {metrics['aucpr']:.4f}, AUROC: {metrics['auroc']:.4f}")
                    
                except Exception as e:
                    self.logger.error(f"Failed to evaluate {model_name}: {str(e)}")
        
        return self.metrics
    
    def generate_visualizations(self) -> None:
        """Generate all visualizations and save to assets directory."""
        if self.test_data is None or not self.predictions:
            raise ValueError("Models must be evaluated first")
        
        assets_dir = Path("assets")
        assets_dir.mkdir(exist_ok=True)
        
        # Generate visualizations for each model
        for model_name, y_scores in self.predictions.items():
            model_dir = assets_dir / model_name
            model_dir.mkdir(exist_ok=True)
            
            # Add scores to test data
            test_data_with_scores = self.test_data.copy()
            test_data_with_scores['anomaly_score'] = y_scores
            
            # Anomaly score distribution
            self.visualizer.plot_anomaly_scores(
                test_data_with_scores,
                save_path=str(model_dir / "anomaly_scores.png")
            )
            
            # ROC curve
            self.visualizer.plot_roc_curve(
                self.test_data['is_anomaly'], y_scores,
                save_path=str(model_dir / "roc_curve.png")
            )
            
            # Precision-Recall curve
            self.visualizer.plot_precision_recall_curve(
                self.test_data['is_anomaly'], y_scores,
                save_path=str(model_dir / "precision_recall.png")
            )
            
            # Confusion matrix
            y_pred = (y_scores > 0.5).astype(int)
            self.visualizer.plot_confusion_matrix(
                self.test_data['is_anomaly'], y_pred,
                save_path=str(model_dir / "confusion_matrix.png")
            )
        
        # Peer group analysis
        self.visualizer.plot_peer_group_analysis(
            self.test_data,
            group_column='department',
            score_column='anomaly_score',
            save_path=str(assets_dir / "peer_group_analysis.png")
        )
        
        # Interactive dashboard
        test_data_with_scores = self.test_data.copy()
        test_data_with_scores['anomaly_score'] = self.predictions['ensemble']
        self.visualizer.create_interactive_dashboard(
            test_data_with_scores,
            save_path=str(assets_dir / "dashboard.html")
        )
        
        self.logger.info("All visualizations generated successfully")
    
    def generate_report(self) -> str:
        """Generate comprehensive evaluation report.
        
        Returns:
            Formatted evaluation report
        """
        report = "User Behavior Analytics - Comprehensive Evaluation Report\n"
        report += "=" * 60 + "\n\n"
        
        # Dataset summary
        report += "Dataset Summary:\n"
        report += f"Total Users: {len(self.user_profiles) if self.user_profiles is not None else 0}\n"
        report += f"Total Sessions: {len(self.session_data) if self.session_data is not None else 0}\n"
        report += f"Anomaly Rate: {self.session_data['is_anomaly'].mean():.3f}\n\n"
        
        # Model performance comparison
        report += "Model Performance Comparison:\n"
        report += "-" * 40 + "\n"
        
        # Create comparison table
        comparison_data = []
        for model_name, metrics in self.metrics.items():
            comparison_data.append({
                'Model': model_name,
                'AUCPR': f"{metrics['aucpr']:.4f}",
                'AUROC': f"{metrics['auroc']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1_score']:.4f}",
                'Alert Workload': f"{metrics['alert_workload']:.2f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        report += comparison_df.to_string(index=False) + "\n\n"
        
        # Detailed metrics for each model
        for model_name, metrics in self.metrics.items():
            report += f"\n{model_name.upper()} - Detailed Metrics:\n"
            report += "-" * 30 + "\n"
            
            # Classification metrics
            report += "Classification Metrics:\n"
            report += f"  Precision: {metrics['precision']:.4f}\n"
            report += f"  Recall: {metrics['recall']:.4f}\n"
            report += f"  F1-Score: {metrics['f1_score']:.4f}\n"
            report += f"  Accuracy: {metrics['accuracy']:.4f}\n"
            report += f"  Specificity: {metrics['specificity']:.4f}\n\n"
            
            # UBA-specific metrics
            report += "UBA-Specific Metrics:\n"
            report += f"  AUCPR: {metrics['aucpr']:.4f}\n"
            report += f"  AUROC: {metrics['auroc']:.4f}\n"
            report += f"  Alert Workload: {metrics['alert_workload']:.2f} alerts/1000 sessions\n\n"
            
            # Precision@K metrics
            report += "Precision@K:\n"
            for k in self.config.evaluation.k_values:
                precision_k = metrics.get(f"precision_at_{k}", 0)
                report += f"  Precision@{k}: {precision_k:.4f}\n"
            
            report += "\n"
        
        return report
    
    def run_full_pipeline(self) -> None:
        """Run the complete UBA pipeline."""
        self.logger.info("Starting UBA pipeline...")
        
        # Generate data
        self.generate_data()
        
        # Process data
        self.process_data()
        
        # Train models
        self.train_models()
        
        # Evaluate models
        self.evaluate_models()
        
        # Generate visualizations
        self.generate_visualizations()
        
        # Generate report
        report = self.generate_report()
        
        # Save report
        with open("assets/evaluation_report.txt", "w") as f:
            f.write(report)
        
        self.logger.info("UBA pipeline completed successfully!")
        print("\n" + report)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="User Behavior Analytics")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["full", "data", "train", "eval", "viz"],
        default="full",
        help="Pipeline mode to run"
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize application
        app = UBAApplication(args.config)
        
        if args.mode == "full":
            app.run_full_pipeline()
        elif args.mode == "data":
            app.generate_data()
            app.process_data()
        elif args.mode == "train":
            app.generate_data()
            app.process_data()
            app.train_models()
        elif args.mode == "eval":
            app.generate_data()
            app.process_data()
            app.train_models()
            app.evaluate_models()
        elif args.mode == "viz":
            app.generate_data()
            app.process_data()
            app.train_models()
            app.evaluate_models()
            app.generate_visualizations()
        
    except Exception as e:
        logging.error(f"Application failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
