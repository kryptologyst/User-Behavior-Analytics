#!/usr/bin/env python3
"""Training script for User Behavior Analytics models."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import UBAApplication


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train UBA models")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Output directory for trained models"
    )
    
    args = parser.parse_args()
    
    # Initialize application
    app = UBAApplication(args.config)
    
    # Run training pipeline
    app.generate_data()
    app.process_data()
    app.train_models()
    
    # Save models
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    for model_name, model in app.models.items():
        model_path = output_dir / f"{model_name}_model.pkl"
        # Note: In a real implementation, you would save the model here
        logging.info(f"Model {model_name} would be saved to {model_path}")
    
    logging.info("Training completed successfully!")


if __name__ == "__main__":
    main()
