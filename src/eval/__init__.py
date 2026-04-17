"""Evaluation metrics and utilities for User Behavior Analytics."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc, average_precision_score, confusion_matrix, precision_recall_curve,
    roc_auc_score, roc_curve
)

from ..utils import safe_divide


class UBAEvaluator:
    """Evaluator for User Behavior Analytics models."""
    
    def __init__(self, config):
        """Initialize UBA evaluator.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.eval_config = config.evaluation
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def evaluate_model(
        self,
        y_true: Union[np.ndarray, pd.Series],
        y_scores: Union[np.ndarray, pd.Series],
        y_pred: Optional[Union[np.ndarray, pd.Series]] = None,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Evaluate model performance with UBA-specific metrics.
        
        Args:
            y_true: True binary labels
            y_scores: Anomaly scores
            y_pred: Predicted binary labels (optional)
            threshold: Threshold for binary classification
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}
        
        # Convert to numpy arrays
        y_true = np.array(y_true)
        y_scores = np.array(y_scores)
        
        if y_pred is None:
            y_pred = (y_scores > threshold).astype(int)
        else:
            y_pred = np.array(y_pred)
        
        # Basic classification metrics
        metrics.update(self._calculate_classification_metrics(y_true, y_pred))
        
        # UBA-specific metrics
        metrics.update(self._calculate_uba_metrics(y_true, y_scores))
        
        # Precision-Recall metrics
        metrics.update(self._calculate_precision_recall_metrics(y_true, y_scores))
        
        # ROC metrics
        metrics.update(self._calculate_roc_metrics(y_true, y_scores))
        
        return metrics
    
    def _calculate_classification_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate basic classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of classification metrics
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        specificity = safe_divide(tn, tn + fp)
        f1_score = safe_divide(2 * precision * recall, precision + recall)
        
        return {
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1_score": f1_score,
            "accuracy": safe_divide(tp + tn, tp + tn + fp + fn),
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn
        }
    
    def _calculate_uba_metrics(
        self, y_true: np.ndarray, y_scores: np.ndarray
    ) -> Dict[str, float]:
        """Calculate UBA-specific metrics.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores
            
        Returns:
            Dictionary of UBA metrics
        """
        metrics = {}
        
        # Precision@K metrics
        for k in self.eval_config.k_values:
            precision_at_k = self._calculate_precision_at_k(y_true, y_scores, k)
            metrics[f"precision_at_{k}"] = precision_at_k
        
        # FPR at different TPR thresholds
        for tpr_threshold in self.eval_config.tpr_thresholds:
            fpr_at_tpr = self._calculate_fpr_at_tpr(y_true, y_scores, tpr_threshold)
            metrics[f"fpr_at_tpr_{tpr_threshold}"] = fpr_at_tpr
        
        # Alert workload (alerts per 1000 sessions)
        total_sessions = len(y_true)
        anomaly_sessions = np.sum(y_true)
        alert_workload = safe_divide(anomaly_sessions * 1000, total_sessions)
        metrics["alert_workload"] = alert_workload
        
        return metrics
    
    def _calculate_precision_at_k(
        self, y_true: np.ndarray, y_scores: np.ndarray, k: int
    ) -> float:
        """Calculate precision at top K predictions.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores
            k: Number of top predictions to consider
            
        Returns:
            Precision at K
        """
        # Get top K indices
        top_k_indices = np.argsort(y_scores)[-k:]
        
        # Calculate precision
        true_positives = np.sum(y_true[top_k_indices])
        precision_at_k = safe_divide(true_positives, k)
        
        return precision_at_k
    
    def _calculate_fpr_at_tpr(
        self, y_true: np.ndarray, y_scores: np.ndarray, tpr_threshold: float
    ) -> float:
        """Calculate FPR at a given TPR threshold.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores
            tpr_threshold: Target TPR threshold
            
        Returns:
            FPR at the given TPR threshold
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        
        # Find threshold that achieves target TPR
        tpr_indices = np.where(tpr >= tpr_threshold)[0]
        if len(tpr_indices) == 0:
            return 1.0  # Cannot achieve target TPR
        
        # Use the threshold that achieves target TPR
        target_threshold_idx = tpr_indices[0]
        fpr_at_tpr = fpr[target_threshold_idx]
        
        return fpr_at_tpr
    
    def _calculate_precision_recall_metrics(
        self, y_true: np.ndarray, y_scores: np.ndarray
    ) -> Dict[str, float]:
        """Calculate precision-recall metrics.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores
            
        Returns:
            Dictionary of precision-recall metrics
        """
        # Calculate AUCPR
        aucpr = average_precision_score(y_true, y_scores)
        
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        
        # Find optimal threshold (maximize F1)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
        
        return {
            "aucpr": aucpr,
            "optimal_threshold": optimal_threshold,
            "optimal_precision": precision[optimal_idx],
            "optimal_recall": recall[optimal_idx],
            "optimal_f1": f1_scores[optimal_idx]
        }
    
    def _calculate_roc_metrics(
        self, y_true: np.ndarray, y_scores: np.ndarray
    ) -> Dict[str, float]:
        """Calculate ROC metrics.
        
        Args:
            y_true: True labels
            y_scores: Anomaly scores
            
        Returns:
            Dictionary of ROC metrics
        """
        # Calculate AUROC
        auroc = roc_auc_score(y_true, y_scores)
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        
        # Find optimal threshold (Youden's J statistic)
        youden_j = tpr - fpr
        optimal_idx = np.argmax(youden_j)
        optimal_threshold = thresholds[optimal_idx]
        
        return {
            "auroc": auroc,
            "optimal_threshold_youden": optimal_threshold,
            "optimal_tpr": tpr[optimal_idx],
            "optimal_fpr": fpr[optimal_idx],
            "youden_j": youden_j[optimal_idx]
        }
    
    def evaluate_drift_detection(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        feature_columns: List[str]
    ) -> Dict[str, float]:
        """Evaluate drift detection capabilities.
        
        Args:
            reference_data: Reference dataset
            current_data: Current dataset
            feature_columns: Columns to analyze for drift
            
        Returns:
            Dictionary of drift metrics
        """
        drift_metrics = {}
        
        for feature in feature_columns:
            if feature in reference_data.columns and feature in current_data.columns:
                ref_values = reference_data[feature].dropna()
                curr_values = current_data[feature].dropna()
                
                if len(ref_values) > 0 and len(curr_values) > 0:
                    # Statistical tests for drift
                    from scipy import stats
                    
                    # Kolmogorov-Smirnov test
                    ks_stat, ks_pvalue = stats.ks_2samp(ref_values, curr_values)
                    
                    # Mean difference
                    mean_diff = abs(np.mean(curr_values) - np.mean(ref_values))
                    mean_diff_pct = safe_divide(mean_diff, np.mean(ref_values)) * 100
                    
                    # Variance difference
                    var_diff = abs(np.var(curr_values) - np.var(ref_values))
                    var_diff_pct = safe_divide(var_diff, np.var(ref_values)) * 100
                    
                    drift_metrics[f"{feature}_ks_statistic"] = ks_stat
                    drift_metrics[f"{feature}_ks_pvalue"] = ks_pvalue
                    drift_metrics[f"{feature}_mean_diff_pct"] = mean_diff_pct
                    drift_metrics[f"{feature}_var_diff_pct"] = var_diff_pct
        
        return drift_metrics
    
    def calculate_peer_group_metrics(
        self,
        data: pd.DataFrame,
        group_column: str,
        score_column: str,
        label_column: str
    ) -> Dict[str, float]:
        """Calculate peer group analysis metrics.
        
        Args:
            data: Dataset with group information
            group_column: Column containing group identifiers
            score_column: Column containing anomaly scores
            label_column: Column containing true labels
            
        Returns:
            Dictionary of peer group metrics
        """
        peer_metrics = {}
        
        # Calculate metrics for each group
        for group in data[group_column].unique():
            group_data = data[data[group_column] == group]
            
            if len(group_data) > 0:
                group_scores = group_data[score_column]
                group_labels = group_data[label_column]
                
                # Group-specific metrics
                group_anomaly_rate = np.mean(group_labels)
                group_avg_score = np.mean(group_scores)
                group_score_std = np.std(group_scores)
                
                peer_metrics[f"{group}_anomaly_rate"] = group_anomaly_rate
                peer_metrics[f"{group}_avg_score"] = group_avg_score
                peer_metrics[f"{group}_score_std"] = group_score_std
        
        # Calculate inter-group variance
        group_means = [peer_metrics[f"{group}_avg_score"] for group in data[group_column].unique()]
        inter_group_variance = np.var(group_means)
        peer_metrics["inter_group_variance"] = inter_group_variance
        
        return peer_metrics
    
    def generate_evaluation_report(
        self,
        metrics: Dict[str, float],
        model_name: str,
        dataset_name: str
    ) -> str:
        """Generate a formatted evaluation report.
        
        Args:
            metrics: Dictionary of evaluation metrics
            model_name: Name of the model
            dataset_name: Name of the dataset
            
        Returns:
            Formatted evaluation report
        """
        report = f"""
User Behavior Analytics - Evaluation Report
==========================================

Model: {model_name}
Dataset: {dataset_name}

Classification Metrics:
----------------------
Precision: {metrics.get('precision', 0):.4f}
Recall: {metrics.get('recall', 0):.4f}
F1-Score: {metrics.get('f1_score', 0):.4f}
Accuracy: {metrics.get('accuracy', 0):.4f}
Specificity: {metrics.get('specificity', 0):.4f}

UBA-Specific Metrics:
-------------------
AUCPR: {metrics.get('aucpr', 0):.4f}
AUROC: {metrics.get('auroc', 0):.4f}
Alert Workload: {metrics.get('alert_workload', 0):.2f} alerts/1000 sessions

Precision@K:
"""
        
        for k in self.eval_config.k_values:
            precision_k = metrics.get(f"precision_at_{k}", 0)
            report += f"Precision@{k}: {precision_k:.4f}\n"
        
        report += "\nFPR at TPR Thresholds:\n"
        for tpr_threshold in self.eval_config.tpr_thresholds:
            fpr_at_tpr = metrics.get(f"fpr_at_tpr_{tpr_threshold}", 0)
            report += f"FPR at TPR {tpr_threshold}: {fpr_at_tpr:.4f}\n"
        
        return report
