#!/usr/bin/env python3
"""Evaluation script for User Behavior Analytics models."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import UBAApplication


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate UBA models")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for evaluation results"
    )
    
    args = parser.parse_args()
    
    # Initialize application
    app = UBAApplication(args.config)
    
    # Run evaluation pipeline
    app.generate_data()
    app.process_data()
    app.train_models()
    app.evaluate_models()
    app.generate_visualizations()
    
    # Generate and save report
    report = app.generate_report()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / "evaluation_report.txt", "w") as f:
        f.write(report)
    
    logging.info("Evaluation completed successfully!")
    print("\n" + report)


if __name__ == "__main__":
    main()
